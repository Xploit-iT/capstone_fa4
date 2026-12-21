import hashlib

from logging_setup import get_logger
from mcp_client import get_client
from rag_rai import current_step
from state import State

logger = get_logger(__name__)


def _sha256(file_path: str) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def monitor_node(state: State) -> dict:
    """Checksum the incoming file and flag whether it's already in the audit trail (via storage-mcp)."""
    checksum = _sha256(state["file_path"])
    result = get_client("STORAGE_MCP_URL").call_tool("check_duplicate_invoice", {"file_hash": checksum})
    skip = bool(result["is_duplicate"])
    if skip:
        current_step().update(metadata={"existing_invoice_id": result.get("existing_invoice_id")})
        logger.info(
            "Skipping already-processed file %s (checksum=%s, existing invoice_id=%s)",
            state["file_path"], checksum, result.get("existing_invoice_id"),
        )
    return {"file_checksum": checksum, "skip": skip}


def route_duplicate(state: State) -> str:
    return "skip" if state.get("skip") else "extract"