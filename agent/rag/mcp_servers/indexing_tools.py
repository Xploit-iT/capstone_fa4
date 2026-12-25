"""MCP tools that index invoices into the Qdrant vector store.

Registered on the storage-mcp server (mcp_servers/storage_server.py) so the tool names and URL that the
indexing node calls stay unchanged.

Tools:
  index_invoice_vectors(invoice_id, text, vendor, language) -> {"status": "indexed", "chunks_indexed"}
  index_invoice_metadata(invoice_id, metadata, vendor, language) -> {"status": "indexed", "chunks_indexed"}
"""

from logging_setup import get_logger
from mcp_servers.common import log_tool_errors
from rag.vector import indexing_service

logger = get_logger(__name__)


def register_indexing_tools(mcp) -> None:
    @mcp.tool()
    def index_invoice_vectors(invoice_id: str, text: str, vendor: str, language: str) -> dict:
        """Chunk `text`, embed it with Bedrock Titan and upsert it into Qdrant (invoice_chunks).
        Returns {"status": "indexed", "chunks_indexed": int}."""
        with log_tool_errors("index_invoice_vectors", invoice_id=invoice_id, vendor=vendor, language=language):
            chunk_count = indexing_service.index_text(invoice_id, text, vendor, language)
        logger.info(
            "tool=index_invoice_vectors invoice_id=%s vendor=%s language=%s -> %d chunk(s) indexed",
            invoice_id, vendor, language, chunk_count,
        )
        return {"status": "indexed", "chunks_indexed": chunk_count}

    @mcp.tool()
    def index_invoice_metadata(invoice_id: str, metadata: dict, vendor: str, language: str) -> dict:
        """Index the invoice header (invoice_number, po_number, invoice_date, currency, total_amount) as one
        searchable chunk, so semantic search can match on these values. The fields are also stored in the
        Qdrant payload. Returns {"status": "indexed", "chunks_indexed": int}."""
        fields = indexing_service.metadata_fields(metadata)
        if not fields:
            return {"status": "indexed", "chunks_indexed": 0}
        with log_tool_errors("index_invoice_metadata", invoice_id=invoice_id, vendor=vendor, language=language):
            indexing_service.index_metadata(invoice_id, fields, vendor, language)
        logger.info("tool=index_invoice_metadata invoice_id=%s fields=%s", invoice_id, sorted(fields))
        return {"status": "indexed", "chunks_indexed": 1}
