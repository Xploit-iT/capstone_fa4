"""Chunking of invoice text and the header-metadata chunk, indexed into Qdrant."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from llm import embedding_model
from rag.vector import qdrant_store

INVOICE_SOURCE_TYPE = "invoice"
INVOICE_METADATA_SOURCE_TYPE = "invoice_metadata"
INVOICE_METADATA_FIELDS = ("invoice_number", "po_number", "invoice_date", "currency", "total_amount")

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    separators=["\n\n", "\n", " ", ""],
)


def chunk_text(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    return [c for c in _splitter.split_text(text) if c.strip()]


def index_text(invoice_id: str, text: str, vendor: str, language: str) -> int:
    """Chunk `text`, embed it and upsert it into Qdrant. Returns the number of chunks indexed."""
    chunks = chunk_text(text)
    qdrant_store.index_chunks(invoice_id, vendor, language, chunks, INVOICE_SOURCE_TYPE, embedding_model)
    return len(chunks)


def metadata_fields(metadata: dict) -> dict:
    return {k: metadata.get(k) for k in INVOICE_METADATA_FIELDS if metadata.get(k) not in (None, "")}


def index_metadata(invoice_id: str, fields: dict, vendor: str, language: str) -> None:
    """Index the header fields as one searchable chunk; the fields are also stored in the Qdrant payload."""
    text = " | ".join(f"{k}: {v}" for k, v in fields.items())
    qdrant_store.index_chunks(
        invoice_id, vendor, language, [text], INVOICE_METADATA_SOURCE_TYPE, embedding_model,
        extra_payload=fields,
    )
