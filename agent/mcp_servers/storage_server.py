"""storage-mcp: PostgreSQL audit persistence and Qdrant vector indexing.

Tools:
  check_duplicate_invoice(file_hash)                    -> {"is_duplicate", "existing_invoice_id"}
  save_invoice_audit_record(invoice_id, status, fields,
                            discrepancies, line_items)  -> {"status": "saved", "invoice_id"}
  index_invoice_vectors(invoice_id, text, vendor, language) -> {"status": "indexed", "chunks_indexed"}
  index_invoice_metadata(invoice_id, metadata, vendor, language) -> {"status": "indexed", "chunks_indexed"}
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from llm import embedding_model
from logging_setup import get_logger
from mcp_servers.common import build_server, log_tool_errors
from services import db, qdrant_store

logger = get_logger(__name__)

# Reserved key in save_invoice_audit_record's `fields` carrying pipeline metadata (not invoice data).
AUDIT_METADATA_KEY = "_audit"
INVOICE_SOURCE_TYPE = "invoice"
INVOICE_METADATA_SOURCE_TYPE = "invoice_metadata"
INVOICE_METADATA_FIELDS = ("invoice_number", "po_number", "invoice_date", "currency", "total_amount")

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    separators=["\n\n", "\n", " ", ""],
)

mcp = build_server("storage-mcp", "STORAGE_MCP_PORT", 8021)


def chunk_text(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    return [c for c in _splitter.split_text(text) if c.strip()]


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


@mcp.tool()
def index_invoice_vectors(invoice_id: str, text: str, vendor: str, language: str) -> dict:
    """Chunk `text`, embed it with Bedrock Titan and upsert it into Qdrant (invoice_chunks).
    Returns {"status": "indexed", "chunks_indexed": int}."""
    with log_tool_errors("index_invoice_vectors", invoice_id=invoice_id, vendor=vendor, language=language):
        chunks = chunk_text(text)
        qdrant_store.index_chunks(invoice_id, vendor, language, chunks, INVOICE_SOURCE_TYPE, embedding_model)
    logger.info(
        "tool=index_invoice_vectors invoice_id=%s vendor=%s language=%s -> %d chunk(s) indexed",
        invoice_id, vendor, language, len(chunks),
    )
    return {"status": "indexed", "chunks_indexed": len(chunks)}


@mcp.tool()
def index_invoice_metadata(invoice_id: str, metadata: dict, vendor: str, language: str) -> dict:
    """Index the invoice header (invoice_number, po_number, invoice_date, currency, total_amount) as one
    searchable chunk, so semantic search can match on these values. The fields are also stored in the
    Qdrant payload. Returns {"status": "indexed", "chunks_indexed": int}."""
    fields = {k: metadata.get(k) for k in INVOICE_METADATA_FIELDS if metadata.get(k) not in (None, "")}
    if not fields:
        return {"status": "indexed", "chunks_indexed": 0}
    text = " | ".join(f"{k}: {v}" for k, v in fields.items())
    with log_tool_errors("index_invoice_metadata", invoice_id=invoice_id, vendor=vendor, language=language):
        qdrant_store.index_chunks(
            invoice_id, vendor, language, [text], INVOICE_METADATA_SOURCE_TYPE, embedding_model,
            extra_payload=fields,
        )
    logger.info("tool=index_invoice_metadata invoice_id=%s fields=%s", invoice_id, sorted(fields))
    return {"status": "indexed", "chunks_indexed": 1}


if __name__ == "__main__":
    mcp.run(transport="sse")
