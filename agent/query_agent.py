"""Tool-calling answer path for /query.

The chat model is given read-only tools backed by knowledge-mcp and erp-mcp and chooses which to call and
when to stop. Structured questions (counts, totals, filters, lists) go through query_invoices, free-text
questions through search_invoice_text. When the loop cannot produce an answer, /query falls back to the
retrieval graph in rag_graph.py.
"""

import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from config import load_persona
from llm import rag_llm
from logging_setup import get_logger
from mcp_client import get_client
from rag_rai import llm_usage_details, trace_step

logger = get_logger(__name__)

MAX_TOOL_STEPS = 6
MAX_HISTORY_TURNS = 5


def _knowledge(tool_name: str, arguments: dict):
    return get_client("KNOWLEDGE_MCP_URL").call_tool(tool_name, arguments)


@tool
def query_invoices(
    filters: list[dict] | None = None,
    aggregate: str = "list",
    metric_field: str | None = None,
    group_by: str | None = None,
    include_failed: bool = False,
    limit: int = 50,
) -> dict:
    """Structured query over all processed invoices. Use it for any question about how many invoices,
    totals, averages, min/max, filtered lists, or grouped figures. Do not count invoices from search results.
    filters: list of {"field", "op", "value"}, ANDed.
      field must be one of:
        - recommendation: allowed values are 'approve' (for approved/auto-approved), 'reject' (for rejected),
          'manual review' (for manual review).
        - validation_status: allowed values are 'clean', 'flagged', or 'failed'.
          NOTE: To find rejected invoices, filter by recommendation='reject' (NOT validation_status='rejected').
        - invoice_number, vendor_name, po_number, currency, source_language (text, case-insensitive)
        - total_amount (number)
        - invoice_date (YYYY-MM-DD)
      op is one of eq, ne, lt, lte, gt, gte, in (value is a list), contains (text only).
    aggregate: list, count, sum, avg, min or max. metric_field is required for sum, avg, min and max
      (total_amount; invoice_date for min and max). group_by is an optional field to group by.
    include_failed: files that could not be processed are excluded unless this is true."""
    return _knowledge("query_invoices", {
        "filters": filters or [],
        "aggregate": aggregate,
        "metric_field": metric_field,
        "group_by": group_by,
        "include_failed": include_failed,
        "limit": limit,
    })


@tool
def search_invoice_text(query: str, invoice_id: str | None = None, top_k: int = 4) -> list[dict]:
    """Semantic search over the text of processed invoices and their audit reports. Use it for questions
    about wording, terms, items or content. Optionally restrict to one invoice_id."""
    return _knowledge("search_invoice_text", {"query": query, "invoice_id": invoice_id, "top_k": top_k})


@tool
def get_invoice_record(invoice_number: str) -> dict | None:
    """Look up one invoice's header (amount, currency, date, vendor, PO, status, recommendation) by its
    invoice number such as INV-2024-001."""
    return _knowledge("get_invoice_record", {"invoice_number": invoice_number})


@tool
def get_invoice_discrepancies(invoice_id: str) -> list[dict]:
    """List the validation discrepancies for one invoice, identified by its invoice_id (not its number)."""
    return _knowledge("get_invoice_discrepancies", {"invoice_id": invoice_id})


@tool
def erp_get_purchase_order(po_number: str) -> dict | None:
    """Look up a purchase order in the ERP by its PO number such as PO-1001. Returns None if not found."""
    return get_client("ERP_MCP_URL").call_tool("erp_get_purchase_order", {"po_number": po_number})


TOOLS = [query_invoices, search_invoice_text, get_invoice_record, get_invoice_discrepancies, erp_get_purchase_order]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def _system_prompt(invoice_id: str | None) -> str:
    context = (
        f"The user is viewing invoice_id {invoice_id}. Use it when they say 'this invoice'."
        if invoice_id
        else "No specific invoice is selected."
    )
    return f"""{load_persona("rag_assistant")}

You answer questions about processed invoices by calling the tools provided.
- Use query_invoices for counts, totals, averages, min/max, filtered lists and grouped figures.
  * For approved or auto-approved invoices, filter by recommendation="approve".
  * For rejected invoices, filter by recommendation="reject" (never validation_status="rejected").
  * For manual review invoices, filter by recommendation="manual review".
  * For questions about general counts across all processed invoices, query the database afresh with query_invoices rather than assuming from conversation history.
- Use search_invoice_text for questions about the content or wording of invoices.
- Use get_invoice_record, get_invoice_discrepancies and erp_get_purchase_order for a specific invoice or PO.
- Quote exact values from tool results. If a tool returns an error, or the data does not answer the question,
  say so plainly instead of guessing.
- Files that could not be processed are excluded from query_invoices unless include_failed is set.
{context}"""


def _history_messages(history: list[dict] | None) -> list:
    messages = []
    complete = [t for t in (history or []) if t.get("question") and t.get("answer")]
    for turn in complete[-MAX_HISTORY_TURNS:]:
        messages.append(HumanMessage(content=turn["question"]))
        messages.append(AIMessage(content=turn["answer"]))
    return messages


def _text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    parts = [b.get("text", "") if isinstance(b, dict) else str(b) for b in content or []]
    return "".join(parts).strip()


def answer_with_tools(
    question: str,
    invoice_id: str | None = None,
    history: list[dict] | None = None,
    model=None,
) -> tuple[str, list[str]] | None:
    """Run the tool loop. Returns (answer, tool_names_called), or None if no answer was reached within
    MAX_TOOL_STEPS so the caller can fall back to retrieval. MCPError propagates to the caller."""
    chat_model = model or rag_llm
    model_id = getattr(chat_model, "model_id", None)
    bound = chat_model.bind_tools(TOOLS)
    messages = [
        SystemMessage(content=_system_prompt(invoice_id)),
        *_history_messages(history),
        HumanMessage(content=question),
    ]
    called: list[str] = []

    with trace_step(
        "Query Agent Execution",
        as_type="agent",
        input=question,
        metadata={"model": model_id, "max_tool_steps": MAX_TOOL_STEPS},
    ) as agent_step:
        for step_number in range(1, MAX_TOOL_STEPS + 1):
            with trace_step(
                "Query Agent LLM", as_type="generation", input={"question": question}, model=model_id,
            ) as llm_step:
                ai = bound.invoke(messages)
                llm_step.update(
                    output={"text": _text(ai.content), "tool_calls": [c["name"] for c in ai.tool_calls]},
                    usage_details=llm_usage_details(getattr(ai, "usage_metadata", None)),
                    metadata={"step": step_number},
                )
            messages.append(ai)
            if not ai.tool_calls:
                answer = _text(ai.content)
                logger.info("Query %r answered via tools %s", question, called)
                agent_step.update(
                    output=answer or None,
                    metadata={"tools_called": called, "llm_steps": step_number, "answered": bool(answer)},
                )
                return (answer, called) if answer else None

            for call in ai.tool_calls:
                called.append(call["name"])
                tool_fn = TOOLS_BY_NAME.get(call["name"])
                try:
                    result = tool_fn.invoke(call["args"]) if tool_fn else {"error": f"unknown tool {call['name']}"}
                except ValueError as exc:
                    # Bad arguments from the model: report them back so it can correct the call.
                    result = {"error": str(exc)}
                logger.info("tool=%s args=%s", call["name"], call["args"])
                messages.append(ToolMessage(content=json.dumps(result, default=str), tool_call_id=call["id"]))

        logger.info("Query %r exceeded %d tool steps; falling back to retrieval", question, MAX_TOOL_STEPS)
        agent_step.update(
            metadata={"tools_called": called, "llm_steps": MAX_TOOL_STEPS, "answered": False},
            level="WARNING",
            status_message="Tool step limit reached; falling back to retrieval graph",
        )
        return None
