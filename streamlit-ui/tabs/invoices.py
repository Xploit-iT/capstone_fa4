import pandas as pd
import streamlit as st

from lib import db, reports
from lib.nav import open_review
from lib.styles import badge_html, page_header


GRID_COLUMNS = 3


def render() -> None:
    page_header("Invoices", "Search, filter and open processed invoices")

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
