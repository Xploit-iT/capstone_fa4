"""Answers a chat question: input guardrails, then routing to the tool-calling query agent (SQL/MCP lookups)
or, when it has no structured answer, to the self-reflective RAG graph; then output guardrails."""

from fastapi import HTTPException
from pydantic import BaseModel

from logging_setup import get_logger
from mcp_client import MCPError
from rag.query import query_agent
from rag_rai import (
    MAX_INPUT_TOKENS,
    RAG_METRICS,
    finish_trace,
    record_input_guard,
    record_output_guard,
    record_rag_scores,
    scan_rag_input,
    scan_rag_output,
    trace_step,
)

logger = get_logger(__name__)

BLOCKED_ANSWER = "Your request could not be processed because it violates safety guidelines."
# Mirrors rag_graph.route_reflection's delivery threshold.
RAG_REFUSAL_THRESHOLD = 0.7


class QueryRequest(BaseModel):
    question: str
    invoice_id: str | None = None
    thread_id: str | None = None


def rag_chat_config(thread_id: str | None) -> dict:
    """Builds the LangGraph config for a RAG chat session.

    Namespaced via a thread_id prefix, not checkpoint_ns: checkpoint_ns is
    LangGraph's subgraph-path mechanism, not a free-form namespace string -
    passing a non-empty checkpoint_ns to get_state()/update_state() makes it
    look for a subgraph node by that name and raise "Subgraph rag_chat not
    found" (rag_app has no such subgraph). Prefixing thread_id itself is a
    plain string and achieves the same goal: these threads never collide
    with the ingestion graph's invoice_id-keyed ones in the same shared
    PostgresSaver checkpointer/langgraph schema.
    """
    return {"configurable": {"thread_id": f"rag_chat:{thread_id or 'anonymous'}"}}


def _guard_output(answer: str) -> dict:
    with trace_step("Output Guardrails", as_type="guardrail", input=answer) as step:
        output_scan = scan_rag_output(answer)
        record_output_guard(step, output_scan)
    return output_scan


def answer_query(req: QueryRequest, root, rag_app) -> dict:
    # thread_id groups turns into one conversation so rag_graph.py's
    # generation_node can see prior Q&A for follow-ups, and so
    # GET /chat/{thread_id}/history can rehydrate the UI after a refresh.
    config = rag_chat_config(req.thread_id)

    with trace_step("Input Guardrails", as_type="guardrail", input=req.question) as step:
        input_scan = scan_rag_input(req.question)
        record_input_guard(step, input_scan, MAX_INPUT_TOKENS)

    if not input_scan["is_valid"]:
        logger.warning("Blocked /query request (thread_id=%s): %s", req.thread_id, input_scan["reason"])
        finish_trace(root, mode="blocked", status="BLOCKED", answer=BLOCKED_ANSWER, reason=input_scan["reason"])
        return {"answer": BLOCKED_ANSWER, "mode": "blocked", "score": 0.0}

    question = input_scan["sanitized_question"]

    try:
        history = (rag_app.get_state(config).values or {}).get("conversation_history") or []
        structured = query_agent.answer_with_tools(question, req.invoice_id, history)

        if structured is not None:
            answer, tools = structured
            answer = _guard_output(answer)["sanitized_answer"]
            # This path never runs the graph, so conversation_history wouldn't
            # otherwise capture it - update_state pushes it through the same
            # accumulating channel (RAGState.conversation_history) as RAG turns,
            # so a page refresh rehydrates the full transcript regardless of
            # which path answered a given question.
            rag_app.update_state(config, {"conversation_history": [{"question": question, "answer": answer}]})
            finish_trace(root, mode="mcp", status="SUCCESS", answer=answer, tools=tools)
            return {
                "answer": answer,
                "mode": "mcp",
                "tools": tools,
            }

        with trace_step("Semantic RAG Graph", as_type="chain", input=question):
            result = rag_app.invoke({
                "question": question,
                "invoice_id": req.invoice_id,
                "retries": 0,
            }, config)
    except MCPError as exc:
        logger.error("MCP call failed while answering %r: %s", question, exc)
        raise HTTPException(status_code=502, detail=f"Knowledge/ERP MCP server unavailable or failed: {exc}")

    rag_scores = {
        metric: result.get(metric)
        for metric in (*RAG_METRICS, "retries")
        if result.get(metric) is not None
    }
    record_rag_scores(root, rag_scores)

    if result["average_score"] <= RAG_REFUSAL_THRESHOLD:
        finish_trace(root, mode="rag", status="UNGROUNDED", answer=None, **rag_scores)
        return {
            "answer": None,
            "mode": "rag",
            "message": "Could not produce a sufficiently grounded answer after 3 retries.",
        }

    answer = _guard_output(result["answer"])["sanitized_answer"]
    finish_trace(root, mode="rag", status="SUCCESS", answer=answer, **rag_scores)

    return {
        "answer": answer,
        "mode": "rag",
        "score": result["average_score"],
    }


def get_chat_history(thread_id: str, rag_app) -> dict:
    """Returns this thread's persisted conversation_history (RAGState, via
    the PostgresSaver checkpointer) so the Streamlit UI can rebuild the
    visible transcript after a page refresh instead of appearing empty."""
    snapshot = rag_app.get_state(rag_chat_config(thread_id))
    history = (snapshot.values or {}).get("conversation_history") or []
    return {"conversation_history": history}