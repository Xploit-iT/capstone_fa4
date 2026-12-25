import json
import os
import re
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from langgraph.checkpoint.postgres import PostgresSaver
from pydantic import BaseModel

from services import db
from graph import build_graph
import job_status
from logging_setup import get_logger
from rag.graph.rag_graph import build_rag_graph
from rag.query.query_service import QueryRequest, answer_query, get_chat_history
from rag_rai import (
    finish_pipeline_trace,
    flush_langfuse,
    pipeline_trace,
    rag_trace,
    traced_node,
)

logger = get_logger(__name__)

INCOMING_DIR = os.environ.get("INCOMING_DIR", "/app/data/incoming")
POLL_INTERVAL_SECONDS = 5
SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".png")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

app_graph = None
rag_app = None
_checkpointer_cm = None
_stop_monitor = threading.Event()
_in_flight: set[str] = set()
_upload_processing_lock = threading.Lock()


def _conn_string() -> str:
    return (
        f"postgresql://{os.environ['POSTGRES_USER']}:{os.environ['POSTGRES_PASSWORD']}"
        f"@{os.environ['POSTGRES_HOST']}:{os.environ.get('POSTGRES_PORT', '5432')}"
        f"/{os.environ['POSTGRES_DB']}?options=-csearch_path%3Dlanggraph"
    )


def _monitor_loop():
    while not _stop_monitor.is_set():
        try:
            for name in os.listdir(INCOMING_DIR):
                path = os.path.join(INCOMING_DIR, name)

                if not os.path.isfile(path) or not name.lower().endswith(SUPPORTED_EXTENSIONS):
                    continue

                if path in _in_flight:
                    continue

                _in_flight.add(path)
                logger.info("Processing %s", path)

                try:
                    invoice_id = str(uuid.uuid4())
                    config = {"configurable": {"thread_id": invoice_id}}
                    inputs = {"file_path": path, "invoice_id": invoice_id}
                    # Processed files stay in INCOMING_DIR and are re-checked every poll; tracing those
                    # duplicate-skip runs would flood LangFuse with a trace per file every few seconds.
                    if db.checksum_exists(db.compute_checksum(path)):
                        app_graph.invoke(inputs, config)
                    else:
                        with pipeline_trace("Process Invoice", invoice_id, {"file_name": name}, "folder-monitor") as root:
                            final_state = app_graph.invoke(inputs, config) or {}
                            # No validation_status means the graph ended early (duplicate check routed to END).
                            finish_pipeline_trace(
                                root, final_state, "SUCCESS" if final_state.get("validation_status") else "SKIPPED",
                            )
                    logger.info("Finished processing %s (invoice_id=%s)", path, invoice_id)

                except Exception as exc:
                    checksum = db.compute_checksum(path)
                    db.insert_failed_invoice(path, checksum, str(exc))
                    logger.exception("Failed to process %s", path)

                finally:
                    _in_flight.discard(path)

        except Exception:
            logger.exception("Monitor loop error")

        time.sleep(POLL_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global app_graph, rag_app, _checkpointer_cm

    _checkpointer_cm = PostgresSaver.from_conn_string(_conn_string())
    checkpointer = _checkpointer_cm.__enter__()
    checkpointer.setup()

    app_graph = build_graph(checkpointer)
    rag_app = build_rag_graph(checkpointer)

    thread = threading.Thread(target=_monitor_loop, daemon=True)
    thread.start()

    yield

    _stop_monitor.set()
    flush_langfuse()
    _checkpointer_cm.__exit__(None, None, None)


app = FastAPI(title="Invoice Auditor Agent", lifespan=lifespan)


@app.get("/health")
def health():
    db.checksum_exists("health-check-noop")
    return {"status": "ok"}


def _safe_upload_name(file_name: str) -> str:
    original = Path(file_name or "invoice").name
    suffix = Path(original).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(original).stem).strip("-") or "invoice"
    return f"{stem}{suffix}"


def _write_upload(file_name: str, content: bytes) -> Path:
    safe_name = _safe_upload_name(file_name)
    destination = Path(INCOMING_DIR) / safe_name
    counter = 1
    while True:
        try:
            with destination.open("xb") as output:
                output.write(content)
            return destination
        except FileExistsError:
            destination = Path(INCOMING_DIR) / f"{Path(safe_name).stem}-{counter}{Path(safe_name).suffix}"
            counter += 1


def _process_upload_job(job_id: str, file_path: Path, file_name: str) -> None:
    try:
        invoice_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": invoice_id}}
        inputs = {"file_path": str(file_path), "invoice_id": invoice_id}
        with _upload_processing_lock:
            with job_status.job_context(job_id):
                with pipeline_trace(
                    "Process Invoice",
                    invoice_id,
                    {"file_name": file_name},
                    "manual-upload",
                ) as root:
                    final_state = app_graph.invoke(inputs, config) or {}
                    finish_pipeline_trace(
                        root,
                        final_state,
                        "SUCCESS" if final_state.get("validation_status") else "SKIPPED",
                    )
        job_status.mark_completed(job_id, final_state.get("invoice_id") or invoice_id)
    except Exception as exc:
        job = job_status.get_job(job_id) or {}
        job_status.mark_failed(job_id, job.get("current_step") or "extract", str(exc))
        logger.exception("Failed to process uploaded invoice %s", file_name)
    finally:
        _in_flight.discard(str(file_path))
        flush_langfuse()


@app.post("/invoices/upload")
async def upload_invoices(files: list[UploadFile] = File(...)):
    jobs = []
    for upload in files:
        job_id = str(uuid.uuid4())
        file_name = upload.filename or "invoice"
        file_path = None
        job_status.create_job(job_id, file_name, upload.size or 0)

        if Path(file_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            job_status.mark_failed(job_id, "upload", "Unsupported file type")
            jobs.append(job_status.get_job(job_id))
            continue

        try:
            content = await upload.read(MAX_UPLOAD_BYTES + 1)
            if len(content) > MAX_UPLOAD_BYTES:
                raise ValueError("File exceeds the 20 MB upload limit")
            job_status.set_file_size(job_id, len(content))
            file_path = _write_upload(file_name, content)
            _in_flight.add(str(file_path))
            job_status.mark_upload_complete(job_id)
            threading.Thread(
                target=_process_upload_job,
                args=(job_id, file_path, file_name),
                daemon=True,
            ).start()
        except Exception as exc:
            if file_path is not None:
                _in_flight.discard(str(file_path))
            job_status.mark_failed(job_id, "upload", str(exc))

        jobs.append(job_status.get_job(job_id))

    return {"jobs": jobs}


@app.get("/invoices/jobs/{job_id}")
def invoice_job_status(job_id: str):
    job = job_status.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Processing job not found")
    return job


RAGAS_PYTHON = "/home/appuser/ragas-venv/bin/python"
_eval_state = {"status": "idle", "error": None}
_eval_lock = threading.Lock()


def _run_eval(limit: int):
    try:
        proc = subprocess.run(
            [RAGAS_PYTHON, "-m", "rag.eval.run_ragas_eval", "--limit", str(limit)],
            cwd="/app", capture_output=True, text=True, timeout=1800,
        )
        if proc.returncode == 0:
            _eval_state.update(status="done", error=None)
        else:
            _eval_state.update(status="failed", error=proc.stderr[-500:])
    except Exception as exc:
        _eval_state.update(status="failed", error=str(exc))


@app.post("/eval/run")
def start_eval(limit: int = 15):
    with _eval_lock:
        if _eval_state["status"] == "running":
            return {"status": "running"}
        _eval_state.update(status="running", error=None)
    threading.Thread(target=_run_eval, args=(limit,), daemon=True).start()
    return {"status": "running"}


@app.get("/eval/status")
def eval_status():
    return _eval_state


MAX_REVALIDATION_ITERATIONS = int(os.environ.get("MAX_REVALIDATION_ITERATIONS", "5"))
# Revalidation runs (reviewer clicks / saved corrections) after which an invoice that still is not
# approved is rejected.
MAX_REVALIDATION_ATTEMPTS = int(os.environ.get("MAX_REVALIDATION_ATTEMPTS", "3"))
REPORTS_DIR = Path(os.environ.get("REPORTS_DIR", "/app/data/reports"))

# Mirrors streamlit-ui/tabs/review.py's EDITABLE_FIELDS - the only header
# fields a reviewer can actually correct via /feedback. Line items and other
# extracted-only fields (e.g. tax_amount) aren't editable, so re-flagging
# discrepancies against them on every /revalidate call would keep an invoice
# stuck in "manual review" forever even after the reviewer fixes everything
# they're able to.
EDITABLE_VALIDATION_FIELDS = {
    "invoice_number",
    "vendor_name",
    "po_number",
    "invoice_date",
    "currency",
    "total_amount",
}


def _is_editable_field_discrepancy(field_name: str | None) -> bool:
    """True if a discrepancy's field_name refers to a header field the
    reviewer can edit. Per-line-item checks are tagged "<check>:<item_code>"
    (e.g. "quantity:SKU123", "unit_price:SKU123", "unknown_sku:SKU123") and
    are always excluded since line items are extracted, not user-editable.
    Compound check names (e.g. "total_amount_arithmetic",
    "currency_not_accepted") are matched by prefix against the editable
    field they validate."""
    if not field_name or ":" in field_name:
        return False
    return field_name in EDITABLE_VALIDATION_FIELDS or any(
        field_name.startswith(f"{key}_") for key in EDITABLE_VALIDATION_FIELDS
    )


def _filter_to_editable_fields(discrepancies: list[dict] | None) -> list[dict]:
    return [d for d in (discrepancies or []) if _is_editable_field_discrepancy(d.get("field_name"))]


def _is_auto_verified(recommendation: str | None) -> bool:
    """Classify whether the recommendation counts as fully auto-approved by the
    LLM-driven business validation, vs. still needing manual review/rejection.

    Keyword-based because nodes/reporter.py (which produces `recommendation`)
    is excluded from this assistant's read access; this mirrors the same
    keyword classification already used by the Streamlit UI's badge styling.
    """
    if not recommendation:
        return False
    r = recommendation.lower()
    return "approve" in r and "manual" not in r


def _summarize_discrepancies(discrepancies: list[dict] | None, missing_fields: list[str] | None = None) -> str:
    """Human-readable "why" summary for the audit trail and the Review tab's
    change panel, built from structured discrepancy rows already produced by
    the validation nodes rather than guessing at their internal reasoning."""
    parts = [
        f"{d.get('field_name')}: invoice={d.get('invoice_value')!r} vs erp={d.get('erp_value')!r} "
        f"(deviation={d.get('deviation_pct')}, severity={d.get('severity')})"
        for d in (discrepancies or [])
    ]
    if missing_fields:
        parts.append(f"missing fields: {', '.join(missing_fields)}")
    return "; ".join(parts) if parts else "No discrepancies detected."


@app.post("/invoices/{invoice_id}/revalidate")
def revalidate(invoice_id: str, triggered_by: str = "manual_revalidate"):
    """Re-run the downstream ingestion pipeline (data validation, business
    validation, reporting, and vector re-indexing/"rechunking") and keep
    looping, bounded by MAX_REVALIDATION_ITERATIONS, until the LLM-driven
    recommendation is auto-approved or the cap is hit.

    Deliberately does NOT re-run extraction/translation/field-parsing: those
    nodes derive extracted_fields fresh from the raw document text and would
    silently overwrite any human corrections already applied via /feedback.
    """
    with pipeline_trace("Revalidate Invoice", invoice_id, {"triggered_by": triggered_by}, triggered_by) as root:
        result = _revalidate(invoice_id, triggered_by)
        attempts = result["attempts"]
        root.update(metadata={"iterations_run": result["iterations_run"], "auto_verified": result["auto_verified"]})
        finish_pipeline_trace(root, {
            "validation_status": result["validation_status"],
            "recommendation": result["recommendation"],
            "discrepancies": attempts[-1]["discrepancies_after"] if attempts else [],
        })
        return result


def _reject_after_max_attempts(invoice_id: str, state: dict, last_attempt: dict, run_number: int) -> None:
    """Final outcome once the reviewer has used up the allowed revalidation attempts without a fix."""
    note = f"Rejected: still not approved after {run_number} revalidation attempts."
    state["recommendation"] = "reject"
    db.set_recommendation(invoice_id, "reject")
    last_attempt["new_recommendation"] = "reject"
    last_attempt["reason_after"] = f"{last_attempt['reason_after']} | {note}"

    report_path = REPORTS_DIR / f"{invoice_id}.json"
    try:
        report = json.loads(report_path.read_text())
        report["recommendation"] = "reject"
        report["summary"] = f"{report.get('summary') or ''} {note}".strip()
        report_path.write_text(json.dumps(report, indent=2))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not update report for %s after rejection: %s", invoice_id, exc)


def _revalidate(invoice_id: str, triggered_by: str) -> dict:
    from nodes.indexer import indexing_node
    from nodes.reporter import reporting_node
    from a2a_client import A2AError
    from a2a_nodes import business_validation_node_a2a
    from rag.vector import qdrant_store

    validate_business = traced_node("Business Validation", business_validation_node_a2a, "evaluator")
    report = traced_node("Reporting", reporting_node)
    index = traced_node("Indexing", indexing_node)

    try:
        state = db.load_state_for_revalidation(invoice_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    reason_rejected_initially = _summarize_discrepancies(
        db.get_discrepancies(invoice_id), state.get("missing_fields")
    )

    run_id = str(uuid.uuid4())
    attempts: list[dict] = []
    previous_status = state.get("validation_status")
    previous_recommendation = state.get("recommendation")
    previous_discrepancies = db.get_discrepancies(invoice_id)

    for iteration in range(1, MAX_REVALIDATION_ITERATIONS + 1):
        pre_iteration_status = state.get("validation_status")
        pre_iteration_recommendation = state.get("recommendation")
        pre_iteration_discrepancies = previous_discrepancies

        try:
            state.update(validate_business(state))
        except A2AError as exc:
            logger.error("Revalidation of %s failed: %s", invoice_id, exc)
            raise HTTPException(
                status_code=502,
                detail=f"Business validation agent unavailable or failed (correlation_id={exc.correlation_id})",
            )

        # Re-validation only rechecks what the reviewer could have just
        # corrected (header fields). Drop discrepancies tied to fields they
        # can't edit (line items, tax_amount, ...) before reporting_node
        # derives validation_status/recommendation from them, so a fix to
        # every editable field can actually reach "approve".
        state["discrepancies"] = _filter_to_editable_fields(state.get("discrepancies"))

        state.update(report(state))

        # index_chunks() upserts rather than replacing by invoice_id, so clear
        # the invoice's prior chunks before each reindex to avoid accumulating
        # stale/duplicate embeddings across loop iterations.
        qdrant_store.delete_invoice_chunks(invoice_id)
        state.update(index(state))

        new_discrepancies = state.get("discrepancies") or []
        auto_verified = _is_auto_verified(state.get("recommendation"))

        attempts.append({
            "invoice_id": invoice_id,
            "run_id": run_id,
            "iteration": iteration,
            "triggered_by": triggered_by,
            "previous_validation_status": previous_status,
            "previous_recommendation": previous_recommendation,
            "new_validation_status": state.get("validation_status"),
            "new_recommendation": state.get("recommendation"),
            "discrepancies_before": previous_discrepancies,
            "discrepancies_after": new_discrepancies,
            "reason_before": _summarize_discrepancies(previous_discrepancies),
            "reason_after": _summarize_discrepancies(new_discrepancies),
            "auto_verified": auto_verified,
        })

        # The validation/business-validation nodes appear to be deterministic
        # rule checks against rules.yaml tolerances, not LLM sampling - so if an
        # iteration produces the exact same outcome as the one before it,
        # further iterations would just repeat the same (expensive: each one
        # re-embeds text via indexing_node) work for no benefit. Stop early.
        unchanged_from_previous_iteration = (
            iteration > 1
            and state.get("validation_status") == pre_iteration_status
            and state.get("recommendation") == pre_iteration_recommendation
            and new_discrepancies == pre_iteration_discrepancies
        )

        previous_status = state.get("validation_status")
        previous_recommendation = state.get("recommendation")
        previous_discrepancies = new_discrepancies

        if auto_verified or unchanged_from_previous_iteration:
            break

    auto_verified_final = attempts[-1]["auto_verified"] if attempts else False
    run_number = db.count_revalidation_runs(invoice_id) + 1
    if attempts and not auto_verified_final and run_number >= MAX_REVALIDATION_ATTEMPTS:
        _reject_after_max_attempts(invoice_id, state, attempts[-1], run_number)

    db.insert_revalidation_attempts(attempts)

    return {
        "validation_status": state["validation_status"],
        "recommendation": state["recommendation"],
        "iterations_run": len(attempts),
        "auto_verified": attempts[-1]["auto_verified"] if attempts else False,
        "reason_rejected_initially": reason_rejected_initially,
        "reason_now": attempts[-1]["reason_after"] if attempts else "No validation performed.",
        "attempts": attempts,
    }


class FeedbackRequest(BaseModel):
    invoice_id: str
    field_name: str
    original_value: str | None = None
    corrected_value: str
    corrected_by: str


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    db.insert_human_feedback(
        req.invoice_id,
        req.field_name,
        req.original_value,
        req.corrected_value,
        req.corrected_by,
    )
    return {"status": "recorded"}


@app.post("/query")
def query(req: QueryRequest):
    # The whole request runs inside one live LangFuse trace so every step below (guardrails, MCP tools,
    # graph nodes, LLM calls) is recorded with its real latency. Tracing is a no-op when LangFuse is off.
    with rag_trace(req.thread_id, req.invoice_id, req.question) as root:
        return answer_query(req, root, rag_app)


@app.get("/chat/{thread_id}/history")
def chat_history(thread_id: str):
    return get_chat_history(thread_id, rag_app)
