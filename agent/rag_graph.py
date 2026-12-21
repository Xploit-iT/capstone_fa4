from services import cache
from llm import rag_llm
from config import load_persona
from logging_setup import get_logger
from mcp_client import get_client
from rag_rai import fence_retrieved_context, llm_usage_details, scan_rag_output, trace_step
from state import RAGState
from langgraph.graph import END, StateGraph

logger = get_logger(__name__)
MAX_RETRIES = 3
BASE_TOP_K = 4
MAX_TOP_K = 20
RAG_MODEL_ID = getattr(rag_llm, "model_id", None)


def _traced_llm_call(name: str, prompt: str, trace_input: dict, attempt: int) -> str:
    """Cached rag_llm call recorded as a LangFuse generation (model, latency, token usage)."""
    with trace_step(name, as_type="generation", input=trace_input, model=RAG_MODEL_ID) as step:
        text, usage = cache.cached_llm_invoke_with_usage(rag_llm, prompt)
        step.update(
            output=text,
            usage_details=llm_usage_details(usage),
            metadata={"attempt": attempt, "cache_hit": usage is None, "prompt_chars": len(prompt)},
        )
        return text


def retrieval_node(state: RAGState) -> dict:
    # Each retry doubles top_k; repeating the same search would return the same chunks and the same failure.
    top_k = min(BASE_TOP_K * 2 ** (state.get("retries") or 0), MAX_TOP_K)
    logger.info("Retrieving top_k=%d chunks via knowledge-mcp for question=%r", top_k, state["question"])

    attempt = (state.get("retries") or 0) + 1
    search_args = {"query": state["question"], "invoice_id": state.get("invoice_id"), "top_k": top_k}
    with trace_step("Retrieval Node", as_type="retriever", input=search_args) as step:
        chunks = get_client("KNOWLEDGE_MCP_URL").call_tool("search_invoice_text", search_args) or []
        scores = [c["score"] for c in chunks if isinstance(c, dict) and isinstance(c.get("score"), (int, float))]
        stats = {"chunks_retrieved": len(chunks), "top_score": max(scores, default=None)}
        step.update(
            output={**stats, "scores": [round(score, 4) for score in scores]},
            metadata={**stats, "attempt": attempt},
        )

    logger.info("Retrieved %d chunk(s)", len(chunks))

    return {"retrieved_chunks": chunks}


def augmentation_node(state: RAGState) -> dict:
    logger.info("Assembling context")

    chunks = state.get("retrieved_chunks") or []
    with trace_step("Context Safety", as_type="guardrail", input={"chunks_in": len(chunks)}) as step:
        # Chunks are untrusted vendor text; fencing keeps embedded instructions from being followed.
        context = fence_retrieved_context(chunks)
        fenced = context.count("<invoice_chunk id=")
        step.update(output={
            "chunks_fenced": fenced,
            "chunks_dropped": len(chunks) - fenced,
            "xml_enclosed": bool(context),
            "context_chars": len(context),
        })

    return {"context": context}


def generation_node(state: RAGState) -> dict:
    logger.info("Generating answer")

    # Bounded to the last 5 turns so the prompt doesn't grow unboundedly over
    # a long-running chat session; only used to resolve follow-up references,
    # not as part of what reflection_node grades (that still scores strictly
    # against this turn's own context/answer, per the source-mandated RAG
    # Triad - conversation history never influences reflection scoring).
    history = (state.get("conversation_history") or [])[-5:]
    history_block = ""
    if history:
        history_block = "Previous conversation (for resolving follow-up references only; " \
            "don't restate earlier answers unless asked):\n" + "\n".join(
                f"Q: {turn['question']}\nA: {turn['answer']}" for turn in history
            ) + "\n\n"

    prompt = f"""{load_persona("rag_assistant")}

Answer the question using only the context below. If the context is insufficient, say so plainly.

{history_block}Context:

{state.get('context', '')}

Question: {state['question']}

Answer:"""

    answer = _traced_llm_call(
        "Generation Node",
        prompt,
        {"question": state["question"], "history_turns": len(history), "prompt": prompt},
        (state.get("retries") or 0) + 1,
    )

    return {"answer": answer}


def finalize_node(state: RAGState) -> dict:
    # Runs only for delivered answers, once per turn, so failed attempts don't become follow-up context.
    # Scrubbed so consumer PII never re-enters future prompts or the rehydrated chat transcript.
    answer = scan_rag_output(state["answer"])["sanitized_answer"]
    return {"conversation_history": [{"question": state["question"], "answer": answer}]}


def reflection_node(state: RAGState) -> dict:
    logger.info("Reflecting on answer quality")

    prompt = f"""Score the answer below on three dimensions, each from 0.0 to 1.0:

- relevance: does the answer address the question?
- groundedness: is the answer supported by the context?
- context_relevance: is the retrieved context relevant to the question?

Respond in exactly this format, no other text:

RELEVANCE: <score>
GROUNDEDNESS: <score>
CONTEXT_RELEVANCE: <score>

Question: {state['question']}
Context: {state.get('context', '')}
Answer: {state.get('answer', '')}
"""

    attempt = (state.get("retries") or 0) + 1
    with trace_step(
        "RAG Triad Reflection", as_type="evaluator", input={"question": state["question"]},
    ) as step:
        content = _traced_llm_call("Reflection LLM", prompt, {"question": state["question"]}, attempt)

        relevance = float(content.split("RELEVANCE:")[1].split("\n")[0].strip())
        groundedness = float(content.split("GROUNDEDNESS:")[1].split("\n")[0].strip())
        context_relevance = float(content.split("CONTEXT_RELEVANCE:")[1].split("\n")[0].strip())

        average = (relevance + groundedness + context_relevance) / 3
        step.update(
            output={
                "relevance": relevance,
                "groundedness": groundedness,
                "context_relevance": context_relevance,
                "average_score": average,
                "decision": route_reflection({"average_score": average, "retries": attempt}),
            },
            metadata={"retries": attempt - 1, "max_retries": MAX_RETRIES},
        )

    logger.info(
        "Reflection scores: relevance=%.2f groundedness=%.2f context_relevance=%.2f average=%.2f",
        relevance, groundedness, context_relevance, average,
    )

    return {
        "relevance": relevance,
        "groundedness": groundedness,
        "context_relevance": context_relevance,
        "average_score": average,
        "retries": attempt,
    }


def route_reflection(state: RAGState) -> str:
    if state["average_score"] > 0.7:
        return "deliver"

    if (state.get("retries") or 0) >= MAX_RETRIES:
        return "give_up"

    return "retry"


def build_rag_graph(checkpointer):
    graph = StateGraph(RAGState)

    graph.add_node("retrieve", retrieval_node)
    graph.add_node("augment", augmentation_node)
    graph.add_node("generate", generation_node)
    graph.add_node("reflect", reflection_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge("retrieve", "augment")
    graph.add_edge("augment", "generate")
    graph.add_edge("generate", "reflect")
    graph.add_edge("finalize", END)

    graph.add_conditional_edges(
        "reflect",
        route_reflection,
        {"retry": "retrieve", "deliver": "finalize", "give_up": END},
    )

    graph.set_entry_point("retrieve")

    # Reuses the same PostgresSaver checkpointer as the ingestion graph
    # (main.py's lifespan) rather than a separate store, consistent with
    # project_implementation.md's "PostgreSQL is the durable system of
    # truth" - callers pass a "rag_chat:"-prefixed thread_id per chat session
    # (see main.py's _rag_chat_config) so these checkpoints never collide
    # with the ingestion graph's invoice_id-keyed ones in the same langgraph
    # schema.
    return graph.compile(checkpointer=checkpointer)