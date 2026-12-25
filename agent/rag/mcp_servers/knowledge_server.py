"""knowledge-mcp: read-only query side (CQRS) over the audit store and the invoice vector index.

storage-mcp is the write server used by the ingestion pipeline; this server only ever reads, and backs the
interactive RAG chat (rag_graph.py) and the structured lookups in main.py's /query endpoint.

Tools:
  search_invoice_text(query, invoice_id=None, top_k=4) -> [{"chunk_text", "invoice_id", "score", ...}]
  get_invoice_record(invoice_number)                  -> {"invoice_id", "invoice_number", ...} | None
  get_invoice_discrepancies(invoice_id)                -> [{"field_name", "invoice_value", "erp_value", ...}]
  query_invoices(filters, aggregate, metric_field, group_by, include_failed, limit) -> count/sum/list/... result
"""

from datetime import date, datetime
from decimal import Decimal

from llm import embedding_model
from logging_setup import get_logger
from mcp_servers.common import build_server, log_tool_errors
from services import db
from rag.vector import qdrant_store

logger = get_logger(__name__)

MAX_TOP_K = 20
INVOICE_RECORD_FIELDS = (
    "invoice_id",
    "invoice_number",
    "vendor_name",
    "po_number",
    "total_amount",
    "currency",
    "invoice_date",
    "validation_status",
    "recommendation",
)

mcp = build_server("knowledge-mcp", "KNOWLEDGE_MCP_PORT", 8023)


def _plain(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def _discrepancy_reason(d: dict) -> str:
    reason = f"{d.get('field_name')}: invoice value {d.get('invoice_value')!r} vs ERP value {d.get('erp_value')!r}"
    if d.get("deviation_pct") is not None:
        reason += f" (deviation {float(d['deviation_pct']):.2%})"
    return reason


@mcp.tool()
def search_invoice_text(query: str, invoice_id: str | None = None, top_k: int = 4) -> list[dict]:
    """Semantic search over indexed invoice text chunks (Bedrock Titan embeddings + Qdrant invoice_chunks).
    Optionally restricted to one invoice_id. Returns [{"chunk_text", "invoice_id", "score", "source_type"}]."""
    top_k = max(1, min(int(top_k), MAX_TOP_K))
    with log_tool_errors("search_invoice_text", query=query, invoice_id=invoice_id, top_k=top_k):
        chunks = qdrant_store.search(query, embedding_model, invoice_id=invoice_id, top_k=top_k)
    logger.info(
        "tool=search_invoice_text invoice_id=%s top_k=%d -> %d chunk(s)", invoice_id, top_k, len(chunks)
    )
    return chunks


@mcp.tool()
def get_invoice_record(invoice_number: str) -> dict | None:
    """Look up the audited invoice header (amount, currency, date, vendor, PO, validation status,
    recommendation) by its invoice number. Returns None if no such invoice has been processed."""
    with log_tool_errors("get_invoice_record", invoice_number=invoice_number):
        row = db.get_invoice_by_number(invoice_number.strip())
    logger.info("tool=get_invoice_record invoice_number=%s -> %s", invoice_number, "found" if row else "not found")
    if row is None:
        return None
    return {field: _plain(row.get(field)) for field in INVOICE_RECORD_FIELDS}


@mcp.tool()
def query_invoices(
    filters: list[dict] | None = None,
    aggregate: str = "list",
    metric_field: str | None = None,
    group_by: str | None = None,
    include_failed: bool = False,
    limit: int = 50,
) -> dict:
    """Structured query over the audited invoice table, for counting, summing, filtering and listing.
    Use this for any question about how many, totals, averages, min/max, or lists of invoices.
    filters: [{"field", "op", "value"}] ANDed together.
      field in:
        - recommendation: allowed values are 'approve' (for approved/auto-approved), 'reject' (for rejected),
          'manual review' (for manual review).
        - validation_status: allowed values are 'clean', 'flagged', 'failed'. Note: for rejected invoices,
          filter by recommendation='reject' (NOT validation_status='rejected').
        - invoice_id, invoice_number, vendor_name, po_number, currency, source_language (text, case-insensitive)
        - total_amount (number)
        - invoice_date (ISO YYYY-MM-DD).
      op in eq, ne, lt, lte, gt, gte, in, contains.
    aggregate: list, count, sum, avg, min, max. metric_field is required for sum/avg/min/max
      (total_amount for sum/avg; total_amount or invoice_date for min/max).
    group_by: a field name to group the aggregate by.
    include_failed: files that could not be processed are excluded unless this is True.
    Returns {"value"} for scalar aggregates, {"groups": [{"group", "value"}]} when grouped,
    or {"rows", "total_matching", "truncated"} for list. Invalid input returns {"error": ...}."""
    with log_tool_errors("query_invoices", aggregate=aggregate, group_by=group_by):
        try:
            result = db.query_invoices(
                filters=filters,
                aggregate=aggregate,
                metric_field=metric_field,
                group_by=group_by,
                include_failed=include_failed,
                limit=limit,
            )
        except ValueError as exc:
            return {"error": str(exc)}
    logger.info("tool=query_invoices aggregate=%s group_by=%s filters=%d", aggregate, group_by, len(filters or []))
    return result


@mcp.tool()
def get_invoice_discrepancies(invoice_id: str) -> list[dict]:
    """List the validation discrepancies recorded for an invoice (by invoice_id, not invoice number).
    Returns [{"field_name", "invoice_value", "erp_value", "deviation_pct", "severity", "reason"}]."""
    with log_tool_errors("get_invoice_discrepancies", invoice_id=invoice_id):
        rows = db.get_discrepancies(invoice_id)
    logger.info("tool=get_invoice_discrepancies invoice_id=%s -> %d discrepancy(ies)", invoice_id, len(rows))
    return [
        {
            "field_name": r.get("field_name"),
            "invoice_value": r.get("invoice_value"),
            "erp_value": r.get("erp_value"),
            "deviation_pct": _plain(r.get("deviation_pct")),
            "severity": r.get("severity"),
            "reason": _discrepancy_reason(r),
        }
        for r in rows
    ]


if __name__ == "__main__":
    mcp.run(transport="sse")
