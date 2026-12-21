"""Thread-safe synchronous client for the MCP servers in mcp_servers/ (HTTP + SSE transport).

Every call opens its own short-lived SSE session on a private event loop in a worker thread, so one
MCPClient can be shared between LangGraph nodes, the monitor thread and ADK `asyncio.to_thread` workers
without any locking, and it is safe to call whether or not the caller already has a running loop.

Failure model (all errors derive from MCPError):
  MCPConfigError      the server URL env var is missing
  MCPUnavailableError the server could not be reached / the SSE session failed
  MCPTimeoutError     no answer within the timeout
  MCPToolError        the tool ran and reported an error (message is the server-side error text)
"""

import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import date, datetime
from decimal import Decimal
from typing import Any
from urllib.parse import urlparse

import httpx
from mcp import ClientSession
from mcp.client.sse import sse_client

from logging_setup import get_logger
from rag_rai.tracing import trace_step

logger = get_logger(__name__)

DEFAULT_TIMEOUT_SECONDS = 120.0
_TOOL_ERROR_PREFIX = "Error executing tool "


class MCPError(Exception):
    def __init__(self, message: str, *, server_url: str | None = None, tool: str | None = None):
        super().__init__(message)
        self.server_url = server_url
        self.tool = tool


class MCPConfigError(MCPError): ...
class MCPUnavailableError(MCPError): ...
class MCPTimeoutError(MCPError): ...
class MCPToolError(MCPError): ...


def _json_default(obj):
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, Decimal):
        return float(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _to_json_safe(arguments: dict) -> dict:
    # State values can carry date/Decimal objects (e.g. revalidation loads them from Postgres).
    return json.loads(json.dumps(arguments, default=_json_default))


def _tool_error_text(result) -> str:
    text = "".join(getattr(c, "text", "") for c in result.content or [])
    # FastMCP wraps tool exceptions as "Error executing tool <name>: <message>".
    if text.startswith(_TOOL_ERROR_PREFIX) and ": " in text:
        text = text.split(": ", 1)[1]
    return text


def _decode_result(result) -> Any:
    structured = result.structuredContent
    if structured is not None:
        # FastMCP wraps non-object return annotations (e.g. `dict | None`) as {"result": ...}.
        if set(structured) == {"result"}:
            return structured["result"]
        return structured
    text = "".join(getattr(c, "text", "") for c in result.content or [])
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _flatten(exc: BaseException) -> list[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for e in exc.exceptions for leaf in _flatten(e)]
    return [exc]


class MCPClient:
    def __init__(self, server_url: str, timeout: float = DEFAULT_TIMEOUT_SECONDS):
        if not server_url:
            raise MCPConfigError("MCP server URL is empty")
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout

    @classmethod
    def from_env(cls, url_var: str) -> "MCPClient":
        url = os.environ.get(url_var, "").strip()
        if not url:
            raise MCPConfigError(f"{url_var} is not set")
        try:
            timeout = float(os.environ.get("MCP_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS))
        except ValueError as exc:
            raise MCPConfigError(f"Invalid MCP_TIMEOUT_SECONDS: {exc}") from exc
        return cls(url, timeout=timeout)

    @property
    def sse_url(self) -> str:
        return self.server_url if self.server_url.endswith("/sse") else f"{self.server_url}/sse"

    def call_tool(self, name: str, arguments: dict | None = None) -> Any:
        """Call one tool and return its decoded result (dict / list / scalar / None)."""
        payload = _to_json_safe(arguments or {})
        with trace_step(
            f"MCP Tool: {name}",
            as_type="tool",
            input=payload,
            metadata={"server": urlparse(self.server_url).hostname, "server_url": self.server_url},
        ) as step:
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(asyncio.run, self._call(name, payload)).result()
            step.update(output=result)
            return result

    async def list_tools(self) -> list[str]:
        async with self._session() as session:
            return [t.name for t in (await session.list_tools()).tools]

    def list_tools_sync(self) -> list[str]:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self.list_tools()).result()

    async def _call(self, name: str, arguments: dict) -> Any:
        try:
            async with asyncio.timeout(self.timeout):
                async with self._session() as session:
                    result = await session.call_tool(name, arguments)
        except MCPError:
            raise
        except BaseException as exc:
            raise self._transport_error(name, exc) from exc

        if result.isError:
            raise MCPToolError(_tool_error_text(result), server_url=self.server_url, tool=name)
        return _decode_result(result)

    @asynccontextmanager
    async def _session(self):
        async with sse_client(self.sse_url, timeout=self.timeout, sse_read_timeout=self.timeout) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session

    def _transport_error(self, tool: str, exc: BaseException) -> MCPError:
        leaves = _flatten(exc)
        ctx = {"server_url": self.server_url, "tool": tool}
        if any(isinstance(e, (TimeoutError, httpx.TimeoutException)) for e in leaves):
            return MCPTimeoutError(f"MCP call {tool!r} to {self.server_url} timed out after {self.timeout}s", **ctx)
        detail = "; ".join(f"{type(e).__name__}: {e}" for e in leaves)
        return MCPUnavailableError(f"MCP call {tool!r} to {self.server_url} failed: {detail}", **ctx)


_clients: dict[str, MCPClient] = {}


def get_client(url_var: str) -> MCPClient:
    """Process-wide MCPClient for the server named by `url_var` (e.g. "STORAGE_MCP_URL")."""
    client = _clients.get(url_var)
    if client is None:
        client = _clients.setdefault(url_var, MCPClient.from_env(url_var))
    return client
