"""erp-mcp: read-only gateway to the mock-ERP HTTP API.

Tools (each returns None when mock-ERP answers 404):
  erp_get_purchase_order(po_number) -> {"po_number", "vendor_id", "currency", "status", "line_items"}
  erp_get_vendor(vendor_id)         -> {"vendor_id", "vendor_name", "country", "default_currency"}
  erp_get_sku_details(sku_code)     -> {"sku_code", "category", "unit_of_measure", "gst_rate"}

Failures are raised as ToolErrors whose message starts with one of the ERROR_* codes below, so callers
(adk_agents/business_validation_agent/erp.py) can map them back to typed errors.
"""

import os
from urllib.parse import quote

import requests
from mcp.server.fastmcp.exceptions import ToolError

from logging_setup import get_logger
from mcp_servers.common import build_server, log_tool_errors

logger = get_logger(__name__)

ERROR_TIMEOUT = "ERP_TIMEOUT"
ERROR_UNAVAILABLE = "ERP_UNAVAILABLE"
ERROR_HTTP = "ERP_HTTP_ERROR"
ERROR_MALFORMED = "ERP_MALFORMED_RESPONSE"

_ERP_HOST = os.environ.get("MOCK_ERP_HOST", "mock-erp")
_ERP_PORT = os.environ.get("MOCK_ERP_PORT", "8000")
ERP_BASE_URL = f"http://{_ERP_HOST}:{_ERP_PORT}"
ERP_TIMEOUT_SECONDS = 5

mcp = build_server("erp-mcp", "ERP_MCP_PORT", 8020)


def _fetch(resource: str, key: str) -> dict | None:
    url = f"{ERP_BASE_URL}/{resource}/{quote(str(key), safe='')}"
    try:
        resp = requests.get(url, timeout=ERP_TIMEOUT_SECONDS)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.Timeout as exc:
        raise ToolError(f"{ERROR_TIMEOUT}: GET {url} timed out: {exc}") from exc
    except requests.exceptions.ConnectionError as exc:
        raise ToolError(f"{ERROR_UNAVAILABLE}: mock-ERP unreachable: {exc}") from exc
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        raise ToolError(f"{ERROR_HTTP} status={status}: GET {url} returned HTTP {status}") from exc
    except (requests.exceptions.JSONDecodeError, ValueError) as exc:
        raise ToolError(f"{ERROR_MALFORMED}: GET {url} returned a body that is not valid JSON: {exc}") from exc
    except requests.exceptions.RequestException as exc:
        raise ToolError(f"{ERROR_UNAVAILABLE}: GET {url} failed: {exc}") from exc


def _get(tool: str, arg: str, resource: str, key: str) -> dict | None:
    with log_tool_errors(tool, **{arg: key}):
        result = _fetch(resource, key)
    logger.info("tool=%s %s=%s -> %s", tool, arg, key, "found" if result is not None else "not found")
    return result


@mcp.tool()
def erp_get_purchase_order(po_number: str) -> dict | None:
    """Look up a purchase order in mock-ERP (GET /po/{po_number}). Returns None if it does not exist."""
    return _get("erp_get_purchase_order", "po_number", "po", po_number)


@mcp.tool()
def erp_get_vendor(vendor_id: str) -> dict | None:
    """Look up a vendor in mock-ERP (GET /vendor/{vendor_id}). Returns None if it does not exist."""
    return _get("erp_get_vendor", "vendor_id", "vendor", vendor_id)


@mcp.tool()
def erp_get_sku_details(sku_code: str) -> dict | None:
    """Look up a SKU in mock-ERP (GET /sku/{sku_code}). Returns None if it does not exist."""
    return _get("erp_get_sku_details", "sku_code", "sku", sku_code)


if __name__ == "__main__":
    mcp.run(transport="sse")
