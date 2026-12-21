from logging_setup import get_logger
from mcp_client import get_client
from state import State

logger = get_logger(__name__)


def extract_node(state: State) -> dict:
    result = get_client("EXTRACTION_MCP_URL").call_tool(
        "extract_document_text", {"file_path": state["file_path"]}
    )
    text, method = result["raw_text"], result["extraction_method"]
    logger.info("Extracted %d chars from %s via %s", len(text), state["file_path"], method)
    return {"raw_extracted_text": text, "extraction_method": method}


def parse_fields_node(state: State) -> dict:
    text = state.get("translated_text") or state["raw_extracted_text"] or ""
    result = get_client("EXTRACTION_MCP_URL").call_tool("parse_invoice_fields", {"raw_text": text})
    fields, line_items = result["extracted_fields"], result["line_items"]
    logger.info("Parsed %d field(s), %d line item(s)", len(fields), len(line_items))
    return {"extracted_fields": fields, "line_items": line_items}