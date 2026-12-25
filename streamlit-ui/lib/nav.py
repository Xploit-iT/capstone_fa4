"""Top-level page navigation shared by app.py and the tabs that link between pages.

st.tabs can't be switched from code, so the app uses a radio-driven nav bar
instead. Any on_click callback can change PAGE_KEY to jump to another page.
"""

import streamlit as st

PAGE_HOME = ":material/home: Home"
PAGE_INVOICES = ":material/receipt_long: Invoices"
PAGE_REVIEW = ":material/rate_review: Review"
PAGE_AUDIT = ":material/history: Audit Trail"
PAGE_CHAT = ":material/forum: Chatbot"
PAGE_RAG_EVAL = ":material/analytics: RAG Evaluation"
PAGE_ABOUT = ":material/info: About"

PAGES = [PAGE_HOME, PAGE_INVOICES, PAGE_REVIEW, PAGE_AUDIT, PAGE_CHAT, PAGE_RAG_EVAL, PAGE_ABOUT]
PAGE_KEY = "active_page"
SELECTED_INVOICE_KEY = "selected_invoice_id"


def open_review(invoice_id: str) -> None:
    """on_click callback: preselects the invoice and switches to the Review page."""
    st.session_state[SELECTED_INVOICE_KEY] = invoice_id
    st.session_state[PAGE_KEY] = PAGE_REVIEW
