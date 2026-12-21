"""ASGI middleware for the A2A servers: shared bearer-token auth and metadata-only request logging."""

import hmac
import json
import logging

from logging_setup import get_logger

logger = get_logger(__name__)

# Agent Cards must stay public so agents are discoverable; everything else (the JSON-RPC endpoint) needs the token.
PUBLIC_PATHS = frozenset({"/.well-known/agent-card.json", "/.well-known/agent.json"})
CORRELATION_HEADER = b"x-correlation-id"


class BearerAuthMiddleware:
    """Pure ASGI (no BaseHTTPMiddleware) so that streamed A2A responses are not buffered."""

    def __init__(self, app, token: str):
        if not token:
            raise ValueError("A2A_AUTH_TOKEN must be set: the A2A server refuses to run without authentication")
        self.app = app
        self._token = token.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope["headers"])
        correlation_id = headers.get(CORRELATION_HEADER, b"-").decode("latin-1")[:64]
        path = scope["path"]
        status = {"code": 0}

        async def send_logged(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        try:
            if path not in PUBLIC_PATHS and not self._authorized(headers.get(b"authorization", b"")):
                await self._reject(send_logged)
                return
            await self.app(scope, receive, send_logged)
        finally:
            # Metadata only: request bodies carry invoice data and are never logged.
            logger.log(
                logging.INFO if status["code"] < 400 else logging.WARNING,
                "A2A %s %s -> %s (correlation_id=%s)",
                scope["method"],
                path,
                status["code"],
                correlation_id,
            )

    def _authorized(self, header: bytes) -> bool:
        scheme, _, credential = header.partition(b" ")
        return scheme.lower() == b"bearer" and hmac.compare_digest(credential.strip(), self._token)

    @staticmethod
    async def _reject(send) -> None:
        body = json.dumps({"error": "unauthorized"}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
