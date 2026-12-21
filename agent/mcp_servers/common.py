import os
from contextlib import contextmanager

from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from logging_setup import get_logger

logger = get_logger(__name__)


def build_server(name: str, port_env: str, default_port: int) -> FastMCP:
    """FastMCP server bound to 0.0.0.0 (reachable on the compose network) with a plain GET /health
    for the compose healthcheck, since the /sse endpoint is a never-ending stream."""
    server = FastMCP(
        name,
        host=os.environ.get("MCP_HOST", "0.0.0.0"),
        port=int(os.environ.get(port_env, default_port)),
    )

    @server.custom_route("/health", methods=["GET"])
    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "server": name})

    return server


def describe(**args) -> str:
    """Compact `key=value` summary of tool arguments for logs; long text is reduced to its length."""
    parts = []
    for key, value in args.items():
        if isinstance(value, str) and len(value) > 80:
            value = f"<{len(value)} chars>"
        elif isinstance(value, (list, dict)):
            value = f"<{type(value).__name__} of {len(value)}>"
        parts.append(f"{key}={value}")
    return " ".join(parts)


@contextmanager
def log_tool_errors(tool: str, **args):
    """Log `tool=<name> <args> -> error: ...` for any failure inside the block, then re-raise it."""
    try:
        yield
    except Exception as exc:
        logger.warning("tool=%s %s -> error: %s", tool, describe(**args), exc)
        raise
