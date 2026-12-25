from html import escape

import pandas as pd
import streamlit as st

from lib import api_client, db, reports
from lib.nav import open_review
from lib.styles import badge_html, page_header, processing_stepper_html


GRID_COLUMNS = 3


def render() -> None:
    page_header("Invoices", "Search, filter and open processed invoices")

    _render_upload_section()

    statuses = ["All"] + db.get_distinct_statuses()
    vendors = ["All"] + db.get_distinct_vendors()

    with st.container(border=True):
        cols = st.columns([2, 1, 1, 1, 1])
        search = cols[0].text_input("Search", placeholder="Invoice #, vendor, or PO #")
        status = cols[1].selectbox("Status", statuses)
        vendor = cols[2].selectbox("Vendor", vendors)
        date_from = cols[3].date_input("From", value=None)
        date_to = cols[4].date_input("To", value=None)

    invoices = db.list_invoices(
        status=status, vendor=vendor, search=search or None,
        date_from=date_from or None, date_to=date_to or None,
    )

    st.caption(f"{len(invoices)} invoice(s) match the current filters.")

    if not invoices:
        st.info("No invoices found. Adjust the filters or wait for new files to be processed.")
    else:
        for start in range(0, len(invoices), GRID_COLUMNS):
            row = invoices[start:start + GRID_COLUMNS]
            cols = st.columns(GRID_COLUMNS, gap="medium")
            for col, inv in zip(cols, row):
                with col:
                    _render_card(inv)

        with st.expander("Export current view as table"):
            df = pd.DataFrame(invoices)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download CSV", df.to_csv(index=False).encode("utf-8"),
                file_name="invoices.csv", mime="text/csv",
            )


def _render_upload_section() -> None:
    with st.container(border=True):
        st.markdown('<div class="card-title">Manual invoice upload</div>', unsafe_allow_html=True)
        st.caption("Upload PDF, PNG, or DOCX files to process them through the invoice pipeline.")

        upload_col, summary_col = st.columns([3, 1], gap="medium")
        with upload_col:
            uploads = st.file_uploader(
                "Invoices",
                type=["pdf", "png", "docx"],
                accept_multiple_files=True,
                label_visibility="collapsed",
                key="manual_invoice_upload",
            )
            if uploads:
                total_bytes = sum(len(upload.getvalue()) for upload in uploads)
                st.caption(f"{len(uploads)} file(s) selected · {_format_bytes(total_bytes)}")

        with summary_col:
            _render_live_upload_summary()
            process = st.button(
                "Process invoices",
                type="primary",
                use_container_width=True,
                disabled=not uploads,
                key="process_manual_invoices",
            )

    if process:
        result = api_client.upload_invoices([
            (upload.name, upload.getvalue()) for upload in uploads
        ])
        if not result.get("ok"):
            st.error(f"Upload failed: {result.get('error', 'Unknown error')}")
        else:
            st.session_state["upload_jobs"] = result.get("jobs", [])
            st.rerun()

    _render_upload_queue()


@st.fragment(run_every=2)
def _render_live_upload_summary() -> None:
    jobs = st.session_state.get("upload_jobs", [])
    _render_upload_summary(jobs)


def _render_upload_summary(jobs: list[dict]) -> None:
    counts = {
        "queued": sum(job.get("status") == "queued" for job in jobs),
        "processing": sum(job.get("status") == "processing" for job in jobs),
        "completed": sum(job.get("status") == "completed" for job in jobs),
        "failed": sum(job.get("status") == "failed" for job in jobs),
    }
    summary = "".join(
        f'<div><div class="count">{count}</div><div class="name">{label}</div></div>'
        for label, count in counts.items()
    )
    st.markdown(f'<div class="upload-summary">{summary}</div>', unsafe_allow_html=True)


@st.fragment(run_every=2)
def _render_upload_queue() -> None:
    jobs = st.session_state.get("upload_jobs", [])
    if not jobs:
        return

    st.markdown("**Processing queue**")
    status_errors = {}
    for job in jobs:
        if job.get("status") not in {"queued", "processing"}:
            continue
        result = api_client.invoice_job_status(job["job_id"])
        if result.get("ok"):
            job.update(result)
        else:
            status_errors[job["job_id"]] = result.get("error", "Unable to retrieve job status")

    st.session_state["upload_jobs"] = jobs
    for job in jobs:
        _render_job(job)
        if job["job_id"] in status_errors:
            st.error(status_errors[job["job_id"]])


def _render_job(job: dict) -> None:
    status = job.get("status", "queued")
    status_label = status.replace("_", " ").title()
    file_name = escape(job.get("file_name") or "invoice")
    file_size = _format_bytes(job.get("file_size") or 0)

    with st.container(border=True):
        head_col, status_col = st.columns([4, 1], gap="medium")
        with head_col:
            st.markdown(
                f'<div class="process-file">{file_name}</div>'
                f'<div class="process-meta">{file_size} · Uploaded for processing</div>',
                unsafe_allow_html=True,
            )
        with status_col:
            st.markdown(badge_html(status, status_label), unsafe_allow_html=True)

        current_step = job.get("current_step") if status == "processing" else ""
        st.markdown(
            processing_stepper_html(
                job.get("completed_steps") or [],
                current_step,
                job.get("failed_step"),
            ),
            unsafe_allow_html=True,
        )

        if status == "failed":
            st.error(job.get("error") or "The invoice failed during processing.")
        elif status == "completed":
            detail = db.get_invoice_detail(job.get("invoice_id")) if job.get("invoice_id") else None
            recommendation = detail.get("recommendation") if detail else None
            if recommendation:
                st.markdown(
                    f'<div style="margin-bottom:8px;">{badge_html(recommendation)}</div>',
                    unsafe_allow_html=True,
                )
            if job.get("invoice_id"):
                st.button(
                    "Open invoice",
                    key=f"open_uploaded_{job['job_id']}",
                    use_container_width=True,
                    on_click=open_review,
                    args=(job["invoice_id"],),
                )


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"



def _render_card(inv: dict) -> None:
    label = inv["invoice_number"] or inv["invoice_id"][:8]
    amount = f"{inv['total_amount']:,.2f}" if inv["total_amount"] is not None else "—"
    with st.container(border=True):
        st.markdown(
            f'<div class="inv-card-title">{label}</div>'
            f'<div class="inv-card-vendor">{inv["vendor_name"] or "—"}</div>'
            f'<div class="inv-card-amount">{amount} <span>{inv["currency"] or ""}</span></div>'
            f'<div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">'
            f'{badge_html(inv["recommendation"])} {badge_html(inv["validation_status"])}</div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Review invoice", key=f"review_{inv['invoice_id']}", use_container_width=True,
            on_click=open_review, args=(inv["invoice_id"],),
        )

        report = reports.get_report(inv["invoice_id"])
        missing_fields = reports.get_missing_values(report)
        expander_label = f"Missing fields & summary ({len(missing_fields)} missing)" if missing_fields \
            else "Missing fields & summary"
        with st.expander(expander_label):
            if report is None:
                st.caption("No report has been generated for this invoice yet.")
            else:
                if missing_fields:
                    st.markdown(
                        " ".join(badge_html(f, label=f) for f in missing_fields),
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption("No required fields are missing.")
                if report.get("summary"):
                    st.info(report["summary"])
                dl_cols = st.columns(2)
                dl_cols[0].download_button(
                    "JSON", reports.to_json_bytes(report),
                    file_name=f"{inv['invoice_id']}.json", mime="application/json",
                    key=f"invoices_dl_json_{inv['invoice_id']}", use_container_width=True,
                )
                html_bytes = reports.to_html_bytes(report)
                dl_cols[1].download_button(
                    "HTML", html_bytes or b"", disabled=html_bytes is None,
                    file_name=f"{inv['invoice_id']}.html", mime="text/html",
                    key=f"invoices_dl_html_{inv['invoice_id']}", use_container_width=True,
                )
