from logging_setup import get_logger
from mcp_client import get_client
from rag_rai import current_step
from state import State

logger = get_logger(__name__)


def indexing_node(state: State) -> dict:
    fields = state.get("extracted_fields") or {}
    vendor = fields.get("vendor_name") or ""
    language = state.get("source_language") or "en"
    invoice_text = state.get("translated_text") or state.get("raw_extracted_text") or ""
    report_summary = state.get("report_summary") or ""

    storage = get_client("STORAGE_MCP_URL")
    chunks_indexed = 0
    for text in (invoice_text, report_summary):
        if not text.strip():
            continue
        result = storage.call_tool(
            "index_invoice_vectors",
            {"invoice_id": state["invoice_id"], "text": text, "vendor": vendor, "language": language},
        )
        chunks_indexed += result["chunks_indexed"]

    current_step().update(metadata={"chunks_indexed": chunks_indexed})
    logger.info("Indexed invoice %s in Qdrant (%d chunk(s))", state["invoice_id"], chunks_indexed)
    return {}