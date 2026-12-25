"""storage-mcp: PostgreSQL audit persistence, plus the Qdrant indexing tools from rag.mcp_servers.indexing_tools.

Tools:
  check_duplicate_invoice(file_hash)                    -> {"is_duplicate", "existing_invoice_id"}
  save_invoice_audit_record(invoice_id, status, fields,
                            discrepancies, line_items)  -> {"status": "saved", "invoice_id"}
  index_invoice_vectors(invoice_id, text, vendor, language) -> {"status": "indexed", "chunks_indexed"}
  index_invoice_metadata(invoice_id, metadata, vendor, language) -> {"status": "indexed", "chunks_indexed"}
"""

from logging_setup import get_logger
from mcp_servers.common import build_server, log_tool_errors
from rag.mcp_servers.indexing_tools import register_indexing_tools
from services import db

logger = get_logger(__name__)

# Reserved key in save_invoice_audit_record's `fields` carrying pipeline metadata (not invoice data).
AUDIT_METADATA_KEY = "_audit"

mcp = build_server("storage-mcp", "STORAGE_MCP_PORT", 8021)
register_indexing_tools(mcp)


@mcp.tool()
def check_duplicate_invoice(file_hash: str) -> dict:
    """Look up an invoice_audit row by the SHA-256 hash of the source file.
    Returns {"is_duplicate": bool, "existing_invoice_id": str | None}."""
    with log_tool_errors("check_duplicate_invoice", file_hash=file_hash):
        existing = db.get_invoice_id_by_checksum(file_hash)
    logger.info(
        "tool=check_duplicate_invoice file_hash=%s -> %s",
        file_hash, f"duplicate of {existing}" if existing else "new",
    )
    return {"is_duplicate": existing is not None, "existing_invoice_id": existing}


@mcp.tool()
def save_invoice_audit_record(
    invoice_id: str, status: str, fields: dict, discrepancies: list, line_items: list
) -> dict:
    """Atomically persist the invoice audit row, its line items and its discrepancies.

    `status` is the validation status ("clean" / "flagged"). `fields` are the extracted invoice fields;
    pipeline metadata goes under fields["_audit"]: file_path, file_checksum, extraction_method,
    raw_extracted_text, translated_text, source_language, translation_confidence, recommendation.
    Returns {"status": "saved", "invoice_id": invoice_id}.
    """
    invoice_fields = dict(fields or {})
    audit = invoice_fields.pop(AUDIT_METADATA_KEY, None) or {}
    with log_tool_errors("save_invoice_audit_record", invoice_id=invoice_id, status=status):
        db.save_invoice_audit_record(
            invoice_id=invoice_id,
            validation_status=status,
            recommendation=audit.get("recommendation"),
            fields=invoice_fields,
            audit=audit,
            discrepancies=discrepancies or [],
            line_items=line_items or [],
        )
    logger.info(
        "tool=save_invoice_audit_record invoice_id=%s status=%s -> saved (%d line item(s), %d discrepancy(ies))",
        invoice_id, status, len(line_items or []), len(discrepancies or []),
    )
    return {"status": "saved", "invoice_id": invoice_id}


if __name__ == "__main__":
    mcp.run(transport="sse")
