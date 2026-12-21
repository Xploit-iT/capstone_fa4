"""Reusable A2A client used by LangGraph to call the ADK agents (Agent Card discovery + message/send).

One `A2AAgentClient` per remote agent; the Translation and Business Validation nodes share all of this logic
and only differ in the text they send and the schema they parse the reply with.

Failure model (all errors derive from A2AError, so a node can catch one type):
  A2AConfigError          missing/invalid configuration (URL, token)
  A2AInvalidRequestError  the payload is rejected locally, before anything is sent
  A2AAuthError            the agent answered 401/403
  A2AUnavailableError     agent unreachable or answering 5xx (retried a bounded number of times)
  A2ATimeoutError         no answer within the timeout (not retried)
  A2ATaskFailedError      the remote task ended failed / rejected / canceled
  A2AProtocolError        anything unexpected (wrong agent, no result, non-final task, JSON-RPC error)
"""

import asyncio
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import httpx
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory, create_text_message_object
from a2a.client.errors import A2AClientError, A2AClientHTTPError, A2AClientTimeoutError
from a2a.types import AgentCard, Message, Task, TaskState

from logging_setup import get_logger
from rag_rai.tracing import trace_step

logger = get_logger(__name__)

CORRELATION_HEADER = "X-Correlation-ID"
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_RETRIES = 2
_MAX_DETAIL_CHARS = 200
_FAILED_STATES = {TaskState.failed, TaskState.rejected, TaskState.canceled}


class A2AError(Exception):
    def __init__(self, message: str, *, agent: str | None = None, correlation_id: str | None = None):
        super().__init__(message)
        self.agent = agent
        self.correlation_id = correlation_id


class A2AConfigError(A2AError): ...
class A2AInvalidRequestError(A2AError): ...
class A2AAuthError(A2AError): ...
class A2AUnavailableError(A2AError): ...
class A2ATimeoutError(A2AError): ...
class A2AProtocolError(A2AError): ...


class A2ATaskFailedError(A2AError):
    def __init__(self, message: str, *, state: str, agent: str | None = None, correlation_id: str | None = None):
        super().__init__(message, agent=agent, correlation_id=correlation_id)
        self.state = state


@dataclass(frozen=True)
class A2ASettings:
    base_url: str
    token: str
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES

    @classmethod
    def from_env(cls, url_var: str) -> "A2ASettings":
        url = os.environ.get(url_var, "").strip()
        token = os.environ.get("A2A_AUTH_TOKEN", "")
        if not url:
            raise A2AConfigError(f"{url_var} is not set")
        if not token:
            raise A2AConfigError("A2A_AUTH_TOKEN is not set")
        try:
            timeout = float(os.environ.get("A2A_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS))
            retries = int(os.environ.get("A2A_MAX_RETRIES", DEFAULT_MAX_RETRIES))
        except ValueError as exc:
            raise A2AConfigError(f"Invalid A2A_TIMEOUT_SECONDS / A2A_MAX_RETRIES: {exc}") from exc
        if timeout <= 0 or retries < 0:
            raise A2AConfigError("A2A_TIMEOUT_SECONDS must be > 0 and A2A_MAX_RETRIES >= 0")
        return cls(base_url=url, token=token, timeout=timeout, max_retries=retries)


def _message_text(message: Message | None) -> str:
    if message is None:
        return ""
    return "".join(p.root.text for p in message.parts if getattr(p.root, "kind", None) == "text")


def extract_result_text(task: Task) -> str:
    """Text of the last artifact of a completed task (the agent's final response)."""
    for artifact in reversed(task.artifacts or []):
        text = "".join(p.root.text for p in artifact.parts if getattr(p.root, "kind", None) == "text")
        if text:
            return text
    return ""


class A2AAgentClient:
    def __init__(self, expected_name: str, settings: A2ASettings, retry_backoff: float = 0.5):
        self.expected_name = expected_name
        self.settings = settings
        self._retry_backoff = retry_backoff
        self._card: AgentCard | None = None

    @classmethod
    def from_env(cls, expected_name: str, url_var: str) -> "A2AAgentClient":
        return cls(expected_name, A2ASettings.from_env(url_var))

    async def send_text(
        self, text: str, *, correlation_id: str | None = None, invoice_id: str | None = None
    ) -> str:
        """Send one text message and return the text of the agent's final artifact.

        The correlation id travels in the X-Correlation-ID header and the message metadata; it is also
        what the server logs. Invoice content itself is never logged here.
        """
        correlation_id = correlation_id or str(uuid.uuid4())
        attempts = self.settings.max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                return await self._send_once(text, correlation_id, invoice_id)
            except A2AUnavailableError as exc:
                if attempt == attempts:
                    raise
                logger.warning(
                    "A2A %s unavailable (attempt %d/%d, correlation_id=%s): %s",
                    self.expected_name, attempt, attempts, correlation_id, exc,
                )
                await asyncio.sleep(self._retry_backoff * attempt)
        raise AssertionError("unreachable")

    def send_text_sync(self, text: str, **kwargs) -> str:
        """Blocking variant for synchronous LangGraph nodes. Runs in a worker thread with its own event loop,
        so it is safe whether or not the caller already has a running loop."""
        # Generated here (not in send_text) so the LangFuse span can show the id the agent server logs.
        kwargs["correlation_id"] = kwargs.get("correlation_id") or str(uuid.uuid4())
        with trace_step(
            f"A2A Agent: {self.expected_name}",
            as_type="agent",
            input=text,
            metadata={"correlation_id": kwargs["correlation_id"], "invoice_id": kwargs.get("invoice_id")},
        ) as step:
            with ThreadPoolExecutor(max_workers=1) as pool:
                reply = pool.submit(asyncio.run, self.send_text(text, **kwargs)).result()
            step.update(output=reply)
            return reply

    async def _send_once(self, text: str, correlation_id: str, invoice_id: str | None) -> str:
        started = time.monotonic()
        headers = {"Authorization": f"Bearer {self.settings.token}", CORRELATION_HEADER: correlation_id}
        timeout = httpx.Timeout(self.settings.timeout)
        try:
            async with httpx.AsyncClient(headers=headers, timeout=timeout) as http:
                card = await self._discover(http, correlation_id)
                config = ClientConfig(httpx_client=http, streaming=False)
                client = ClientFactory(config).create(card)

                message = create_text_message_object(content=text)
                message.metadata = {"correlation_id": correlation_id, "invoice_id": invoice_id}

                final = None
                async for event in client.send_message(message):
                    final = event
        except A2AClientTimeoutError as exc:
            raise A2ATimeoutError(self._msg("timed out", timeout=self.settings.timeout), **self._ctx(correlation_id)) from exc
        except httpx.TimeoutException as exc:
            raise A2ATimeoutError(self._msg("timed out", timeout=self.settings.timeout), **self._ctx(correlation_id)) from exc
        except A2AClientHTTPError as exc:
            raise self._http_error(exc.status_code, correlation_id) from exc
        except httpx.RequestError as exc:
            raise A2AUnavailableError(self._msg(f"unreachable ({type(exc).__name__})"), **self._ctx(correlation_id)) from exc
        except A2AClientError as exc:
            raise A2AProtocolError(self._msg(f"protocol error: {exc}"), **self._ctx(correlation_id)) from exc

        result = self._result_text(final, correlation_id)
        logger.info(
            "A2A %s completed in %.2fs (correlation_id=%s, invoice_id=%s)",
            self.expected_name, time.monotonic() - started, correlation_id, invoice_id,
        )
        return result

    async def _discover(self, http: httpx.AsyncClient, correlation_id: str) -> AgentCard:
        if self._card is None:
            try:
                card = await A2ACardResolver(http, self.settings.base_url).get_agent_card()
            except A2AClientHTTPError as exc:
                raise self._http_error(exc.status_code, correlation_id) from exc
            except A2AClientError as exc:
                raise A2AProtocolError(self._msg(f"invalid Agent Card: {exc}"), **self._ctx(correlation_id)) from exc
            if card.name != self.expected_name:
                raise A2AProtocolError(
                    self._msg(f"endpoint serves agent {card.name!r}, expected {self.expected_name!r}"),
                    **self._ctx(correlation_id),
                )
            self._card = card
        return self._card

    def _result_text(self, final, correlation_id: str) -> str:
        ctx = self._ctx(correlation_id)
        task = final[0] if isinstance(final, tuple) else None
        if isinstance(final, Message):
            text = _message_text(final)
            if not text:
                raise A2AProtocolError(self._msg("empty reply"), **ctx)
            return text
        if task is None:
            raise A2AProtocolError(self._msg("no response received"), **ctx)

        state = task.status.state
        if state in _FAILED_STATES:
            # The ADK executor only forwards str(exception), so the message text is all we have. It can quote
            # input values (e.g. validation errors), so keep it short.
            detail = (_message_text(task.status.message) or "no detail")[:_MAX_DETAIL_CHARS]
            raise A2ATaskFailedError(self._msg(f"task {state.value}: {detail}"), state=state.value, **ctx)
        if state != TaskState.completed:
            raise A2AProtocolError(self._msg(f"task ended in non-final state {state.value}"), **ctx)

        text = extract_result_text(task)
        if not text:
            raise A2AProtocolError(self._msg("task completed without a result artifact"), **ctx)
        return text

    def _http_error(self, status: int, correlation_id: str) -> A2AError:
        ctx = self._ctx(correlation_id)
        if status in (401, 403):
            return A2AAuthError(self._msg(f"authentication rejected (HTTP {status})"), **ctx)
        if status >= 500:
            return A2AUnavailableError(self._msg(f"unavailable (HTTP {status})"), **ctx)
        return A2AProtocolError(self._msg(f"HTTP {status}"), **ctx)

    def _msg(self, text: str, timeout: float | None = None) -> str:
        suffix = f" after {timeout:g}s" if timeout else ""
        return f"A2A agent {self.expected_name!r}: {text}{suffix}"

    def _ctx(self, correlation_id: str) -> dict:
        return {"agent": self.expected_name, "correlation_id": correlation_id}
