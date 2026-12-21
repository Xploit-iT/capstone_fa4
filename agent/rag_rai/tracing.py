import functools
import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator

from logging_setup import get_logger
from rag_rai.guards import mask_consumer_pii

logger = get_logger(__name__)

_langfuse = None
TRACE_NAME = "Ask Invoice Assistant"
TRACE_TAGS = ["invoice-auditor", "rag-guardrails"]
RAG_METRICS = ("relevance", "groundedness", "context_relevance", "average_score")
PIPELINE_TAGS = ["invoice-auditor", "document-processing"]
# Steps are only recorded inside a rag_trace()/pipeline_trace(), so stray calls never create orphan traces.
_trace_active: ContextVar[bool] = ContextVar("langfuse_trace_active", default=False)
_current_step: ContextVar["TraceStep | None"] = ContextVar("langfuse_current_step", default=None)
_MAX_TEXT_CHARS = 2000
_MAX_LIST_ITEMS = 20


def get_langfuse_client():
    """Returns a cached Langfuse client, or None when unconfigured/unavailable."""
    global _langfuse
    if _langfuse is None:
        _langfuse = False
        public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
        secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
        host = os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com"
        if public_key and secret_key:
            try:
                from langfuse import Langfuse
                client = Langfuse(public_key=public_key, secret_key=secret_key, host=host)
                # Traces are sent in the background, so bad keys/region would otherwise fail silently.
                client.auth_check()
                _langfuse = client
                logger.info("LangFuse client initialized (host=%s)", host)
            except Exception as exc:
                logger.warning("LangFuse disabled; check keys and LANGFUSE_HOST region (host=%s): %s", host, exc)
    return _langfuse or None


def sanitize_for_trace(value: Any, max_chars: int = _MAX_TEXT_CHARS) -> Any:
    """PII-masked, size-capped copy of a span payload; keeps dict/list shape so LangFuse renders it as JSON."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): sanitize_for_trace(v, max_chars) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [sanitize_for_trace(v, max_chars) for v in value[:_MAX_LIST_ITEMS]]
        if len(value) > _MAX_LIST_ITEMS:
            items.append(f"... {len(value) - _MAX_LIST_ITEMS} more item(s)")
        return items
    # Mask before truncating so a cut can never leave a partial card number exposed.
    text, _ = mask_consumer_pii(value if isinstance(value, str) else str(value))
    if len(text) > max_chars:
        text = f"{text[:max_chars]}... [truncated {len(text) - max_chars} chars]"
    return text


def _sanitize_fields(fields: dict[str, Any]) -> dict[str, Any]:
    for key in ("input", "output", "status_message"):
        if fields.get(key) is not None:
            fields[key] = sanitize_for_trace(fields[key])
    return fields


class TraceStep:
    """Handle to one LangFuse observation; every method is a silent no-op when tracing is off."""

    def __init__(self, observation: Any = None):
        self._obs = observation

    def update(self, **fields: Any) -> None:
        if self._obs is None:
            return
        try:
            self._obs.update(**_sanitize_fields(fields))
        except Exception as exc:
            logger.debug("LangFuse step update failed: %s", exc)

    def score(self, name: str, value: Any, comment: str | None = None) -> None:
        """Attaches a numeric score to the enclosing trace."""
        if self._obs is None:
            return
        try:
            self._obs.score_trace(name=name, value=float(value or 0.0), comment=comment)
        except Exception as exc:
            logger.debug("LangFuse score %r failed: %s", name, exc)

    def event(self, name: str, **fields: Any) -> None:
        if self._obs is None:
            return
        try:
            self._obs.create_event(name=name, **_sanitize_fields(fields))
        except Exception as exc:
            logger.debug("LangFuse event %r failed: %s", name, exc)


@contextmanager
def trace_step(name: str, *, as_type: str = "span", input: Any = None, **fields: Any) -> Iterator[TraceStep]:
    """Times the enclosed block as a child observation of the current trace.

    No-op outside a rag_trace()/pipeline_trace(). Telemetry failures are logged and swallowed; an exception raised by the
    block marks the step ERROR and is re-raised unchanged.
    """
    client = get_langfuse_client() if _trace_active.get() else None
    step = TraceStep()
    cm = None
    if client:
        try:
            cm = client.start_as_current_observation(
                name=name, as_type=as_type, input=sanitize_for_trace(input), **fields,
            )
            step = TraceStep(cm.__enter__())
        except Exception as exc:
            cm = None
            logger.warning("Failed to start LangFuse step %r: %s", name, exc)
    step_token = _current_step.set(step)
    try:
        yield step
    except BaseException as exc:
        step.update(level="ERROR", status_message=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _current_step.reset(step_token)
        if cm is not None:
            try:
                cm.__exit__(None, None, None)
            except Exception as exc:
                logger.debug("Failed to end LangFuse step %r: %s", name, exc)


@contextmanager
def _root_trace(
    name: str, *, tags: list[str], user_id: str, session_id: str | None, input: Any, metadata: dict[str, str],
) -> Iterator[TraceStep]:
    """Opens a live top-level trace; every trace_step() inside it (in any module) nests underneath."""
    token = _trace_active.set(True)
    attributes = None
    try:
        if get_langfuse_client():
            try:
                from langfuse import propagate_attributes

                extra = {"metadata": metadata} if metadata else {}
                attributes = propagate_attributes(
                    trace_name=name, user_id=user_id, session_id=session_id, tags=tags, **extra,
                )
                attributes.__enter__()
            except Exception as exc:
                attributes = None
                logger.warning("Failed to set LangFuse trace attributes: %s", exc)
        with trace_step(name, input=input) as root:
            yield root
    finally:
        if attributes is not None:
            try:
                attributes.__exit__(None, None, None)
            except Exception as exc:
                logger.debug("Failed to reset LangFuse trace attributes: %s", exc)
        _trace_active.reset(token)


def rag_trace(thread_id: str | None, invoice_id: str | None, question: str):
    """Trace for one chatbot /query request."""
    return _root_trace(
        TRACE_NAME,
        tags=TRACE_TAGS,
        user_id=thread_id or "anonymous",
        session_id=thread_id,
        input=question,
        metadata={"invoice_id": str(invoice_id)} if invoice_id else {},
    )


def pipeline_trace(name: str, invoice_id: str, input: Any, triggered_by: str):
    """Trace for one document-processing run; session_id=invoice_id groups an invoice's runs together."""
    return _root_trace(
        name,
        tags=PIPELINE_TAGS,
        user_id=triggered_by,
        session_id=invoice_id,
        input=input,
        metadata={"invoice_id": str(invoice_id), "triggered_by": triggered_by},
    )


def traced_node(name: str, node: Callable[[dict], dict], as_type: str = "span") -> Callable[[dict], dict]:
    """Wraps a LangGraph node so each run is a timed step recording the state keys it produced."""

    @functools.wraps(node)
    def wrapper(state: dict) -> dict:
        with trace_step(name, as_type=as_type, input={"invoice_id": state.get("invoice_id")}) as step:
            result = node(state)
            step.update(output=result)
            return result

    return wrapper


def finish_pipeline_trace(root: TraceStep, state: dict, status: str = "SUCCESS") -> None:
    """Records the processed invoice's outcome and quality scores on the pipeline trace."""
    discrepancies = state.get("discrepancies") or []
    missing = state.get("missing_fields") or []
    outcome = {
        "validation_status": state.get("validation_status"),
        "recommendation": state.get("recommendation"),
        "discrepancy_count": len(discrepancies),
        "missing_field_count": len(missing),
        "source_language": state.get("source_language"),
    }
    root.update(
        output=outcome,
        metadata={"status": status},
        level=None if status == "SUCCESS" else "WARNING",
    )
    root.score("discrepancy_count", len(discrepancies), "Discrepancies after business validation")
    root.score("missing_field_count", len(missing), "Required fields missing after extraction")
    if state.get("translation_confidence") is not None:
        root.score("translation_confidence", state["translation_confidence"], "A2A translation agent")


def record_input_guard(step: TraceStep, input_scan: dict[str, Any], max_tokens: int) -> None:
    blocked = not input_scan.get("is_valid", True)
    reason = input_scan.get("reason")
    step.update(
        output={"is_valid": input_scan.get("is_valid"), "status": "BLOCKED" if blocked else "PASSED", "reason": reason},
        metadata={"token_count": input_scan.get("token_count"), "max_limit": max_tokens},
        level="WARNING" if blocked else None,
        status_message=reason,
    )
    step.score("prompt_injection_risk", input_scan.get("injection_score"), reason or "LLM Guard input scan")
    step.score("toxicity_risk", input_scan.get("toxicity_score"), "LLM Guard toxicity scan (question)")


def record_output_guard(step: TraceStep, output_scan: dict[str, Any]) -> None:
    redacted = output_scan.get("redacted_count") or 0
    withheld = not output_scan.get("is_valid", True)
    step.update(
        output={"status": "WITHHELD" if withheld else "PASSED", "answer": output_scan.get("sanitized_answer")},
        metadata={"redacted_count": redacted, "withheld_toxic": withheld},
        level="WARNING" if redacted or withheld else None,
    )
    step.score("output_pii_risk", output_scan.get("pii_score"), "Output PII scan")
    step.score("output_toxicity_risk", output_scan.get("toxicity_score"), "LLM Guard toxicity scan (answer)")


def record_rag_scores(step: TraceStep, rag_scores: dict[str, Any]) -> None:
    for metric in RAG_METRICS:
        if rag_scores.get(metric) is not None:
            step.score(f"rag_{metric}", rag_scores[metric])


def finish_trace(root: TraceStep, *, mode: str, status: str, answer: Any, **metadata: Any) -> None:
    """Sets the trace's final output/status and records the Response Delivery event."""
    root.update(
        output=answer,
        metadata={"mode": mode, "status": status, **metadata},
        level=None if status == "SUCCESS" else "WARNING",
    )
    root.event("Response Delivery", output={"mode": mode, "status": status}, metadata={"http_status": 200})


def current_step() -> TraceStep:
    """The innermost active step (e.g. the node span from traced_node), for adding details from inside it."""
    return _current_step.get() or TraceStep()


def traced_llm_invoke(name: str, model: Any, prompt: Any, trace_input: Any = None) -> Any:
    """model.invoke(prompt) recorded as a LangFuse generation (model id, latency, token usage)."""
    with trace_step(
        name, as_type="generation", input=prompt if trace_input is None else trace_input,
        model=getattr(model, "model_id", None),
    ) as step:
        message = model.invoke(prompt)
        step.update(
            output=getattr(message, "content", message),
            usage_details=llm_usage_details(getattr(message, "usage_metadata", None)),
        )
        return message


def llm_usage_details(usage_metadata: dict[str, Any] | None) -> dict[str, int] | None:
    """Maps LangChain usage_metadata to LangFuse usage_details."""
    if not usage_metadata:
        return None
    mapping = {"input": "input_tokens", "output": "output_tokens", "total": "total_tokens"}
    usage = {key: int(usage_metadata[src]) for key, src in mapping.items() if usage_metadata.get(src) is not None}
    return usage or None

def flush_langfuse() -> None:
    """Sends any buffered traces; call on shutdown."""
    client = get_langfuse_client()
    if client:
        try:
            client.flush()
        except Exception as exc:
            logger.warning("Failed to flush LangFuse traces: %s", exc)
