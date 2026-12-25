"""Thread-safe per-file processing status used by the upload API."""

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Iterator

_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_current_job_id: ContextVar[str | None] = ContextVar("current_job_id", default=None)

STEPS = ("upload", "extract", "translate", "validate", "recommend")


def create_job(job_id: str, file_name: str, file_size: int) -> dict:
    job = {
        "job_id": job_id,
        "file_name": file_name,
        "file_size": file_size,
        "status": "queued",
        "current_step": "upload",
        "completed_steps": [],
        "failed_step": None,
        "error": None,
        "invoice_id": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    with _lock:
        _jobs[job_id] = job
    return dict(job)


def get_job(job_id: str) -> dict | None:
    with _lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None


def mark_upload_complete(job_id: str) -> None:
    _update_job(job_id, status="queued", current_step="extract", completed_steps=["upload"])


def set_file_size(job_id: str, file_size: int) -> None:
    _update_job(job_id, file_size=file_size)


def start_step(step: str) -> None:
    job_id = _current_job_id.get()
    if job_id:
        _update_job(job_id, status="processing", current_step=step)


def complete_step(step: str) -> None:
    job_id = _current_job_id.get()
    if not job_id:
        return
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return
        completed = list(job["completed_steps"])
        if step not in completed:
            completed.append(step)
        job["completed_steps"] = completed
        job["updated_at"] = datetime.now(timezone.utc).isoformat()


def fail_step(step: str, error: str) -> None:
    job_id = _current_job_id.get()
    if job_id:
        _update_job(
            job_id,
            status="failed",
            current_step=step,
            failed_step=step,
            error=error,
        )


def mark_completed(job_id: str, invoice_id: str | None = None) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return
        completed = list(job["completed_steps"])
        for step in STEPS:
            if step not in completed:
                completed.append(step)
        job.update(
            status="completed",
            current_step="recommend",
            completed_steps=completed,
            failed_step=None,
            error=None,
            invoice_id=invoice_id,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )


def mark_failed(job_id: str, step: str, error: str) -> None:
    _update_job(
        job_id,
        status="failed",
        current_step=step,
        failed_step=step,
        error=error,
    )


@contextmanager
def job_context(job_id: str) -> Iterator[None]:
    token = _current_job_id.set(job_id)
    try:
        yield
    finally:
        _current_job_id.reset(token)


def _update_job(job_id: str, **fields) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return
        job.update(fields)
        job["updated_at"] = datetime.now(timezone.utc).isoformat()
