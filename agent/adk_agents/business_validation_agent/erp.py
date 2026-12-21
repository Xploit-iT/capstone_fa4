"""Validated access to mock-ERP through the erp-mcp server (mcp_servers/erp_server.py).

erp-mcp makes the HTTP calls (same mock-ERP URLs, 5 s timeout, 404 -> None). This module only maps its
failures to the typed errors in errors.py and validates the response bodies against the documented
mock-ERP response models (mock-erp/models.py). It never touches the mock-ERP database.
"""

from pydantic import BaseModel, ValidationError

from mcp_client import MCPClient, MCPTimeoutError, MCPToolError, MCPUnavailableError, get_client

from .errors import (
    ErpHttpError,
    ErpTimeoutError,
    ErpUnavailableError,
    MalformedErpResponseError,
)

# Error codes prefixed to erp-mcp tool error messages (mirrors mcp_servers/erp_server.py).
_ERR_TIMEOUT = "ERP_TIMEOUT"
_ERR_HTTP = "ERP_HTTP_ERROR"
_ERR_MALFORMED = "ERP_MALFORMED_RESPONSE"


class ErpVendor(BaseModel):
    vendor_id: str
    vendor_name: str
    country: str | None = None
    default_currency: str


class ErpSku(BaseModel):
    sku_code: str
    category: str | None = None
    unit_of_measure: str | None = None
    gst_rate: float | None = None


class ErpPoLine(BaseModel):
    sku_code: str
    quantity: float
    unit_price: float


class ErpPurchaseOrder(BaseModel):
    po_number: str
    vendor_id: str
    currency: str
    status: str | None = None
    line_items: list[ErpPoLine]


class ErpGateway:
    """Each getter returns a validated model, or None when mock-ERP answers 404."""

    def __init__(self, client: MCPClient | None = None):
        self._client = client or get_client("ERP_MCP_URL")

    def get_purchase_order(self, po_number: str) -> ErpPurchaseOrder | None:
        return self._fetch("purchase order", "erp_get_purchase_order", "po_number", po_number, ErpPurchaseOrder)

    def get_vendor(self, vendor_id: str) -> ErpVendor | None:
        return self._fetch("vendor", "erp_get_vendor", "vendor_id", vendor_id, ErpVendor)

    def get_sku(self, sku_code: str | None) -> ErpSku | None:
        # A missing item_code can never match a SKU (mock-ERP would answer 404).
        if sku_code is None:
            return None
        return self._fetch("SKU", "erp_get_sku_details", "sku_code", sku_code, ErpSku)

    def _fetch(self, what: str, tool: str, arg: str, key, model: type[BaseModel]):
        label = f"mock-ERP {what} lookup for {key!r}"
        try:
            payload = self._client.call_tool(tool, {arg: key})
        except MCPToolError as exc:
            raise _classify_tool_error(label, str(exc)) from exc
        except MCPTimeoutError as exc:
            raise ErpTimeoutError(f"{label} timed out: {exc}") from exc
        except MCPUnavailableError as exc:
            raise ErpUnavailableError(f"{label} failed, erp-mcp unreachable: {exc}") from exc

        if payload is None:
            return None
        try:
            return model.model_validate(payload)
        except ValidationError as exc:
            raise MalformedErpResponseError(f"{label} returned an unexpected shape: {exc}") from exc


def _classify_tool_error(label: str, message: str) -> Exception:
    if message.startswith(_ERR_TIMEOUT):
        return ErpTimeoutError(f"{label} timed out: {message}")
    if message.startswith(_ERR_HTTP):
        status = None
        marker = "status="
        if marker in message:
            raw = message.split(marker, 1)[1].split(":", 1)[0].strip()
            status = int(raw) if raw.isdigit() else None
        return ErpHttpError(f"{label} returned HTTP {status}", status_code=status)
    if message.startswith(_ERR_MALFORMED):
        return MalformedErpResponseError(f"{label} returned a body that is not valid JSON: {message}")
    return ErpUnavailableError(f"{label} failed: {message}")
