import pandas as pd
import streamlit as st

from lib import api_client, ragas_results
from lib.styles import PRIMARY, page_header, progress_rows

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


@st.fragment(run_every=5)
def _run_controls() -> None:
    status = api_client.eval_status()
    running = status.get("status") == "running"
    if st.button("Run evaluation now", disabled=running, type="primary"):
        api_client.start_eval()
        st.rerun()
    if running:
        st.info("Evaluation running... refresh this tab when it finishes.")
    elif status.get("status") == "failed":
        st.error(f"Last evaluation failed: {status.get('error')}")
    elif status.get("status") == "done":
        st.success("Evaluation finished. Reload the page to see the new run.")


def render() -> None:
    page_header(
        "RAG evaluation",
        "Offline RAGAS benchmarks: faithfulness, answer relevancy, context precision and recall. "
        "Results are from the last completed run; click the button to compute a fresh one "
        "(takes a few minutes and uses LLM calls).",
    )
    _run_controls()

    runs = ragas_results.list_runs()
    if not runs:
        st.info("No RAGAS evaluation runs found yet. Click **Run evaluation now** above.")
        return

    run_options = {r["stamp"]: r for r in runs}

    with st.container(border=True):
        bar = st.columns([3, 1, 1], vertical_alignment="bottom")
        selected_stamp = bar[0].selectbox("Evaluation run", list(run_options.keys()))
        run = run_options[selected_stamp]
        bar[1].download_button(
            "Download JSON", run["json_path"].read_bytes(),
            file_name=run["json_path"].name, mime="application/json",
            key=f"ragas_dl_json_{selected_stamp}", use_container_width=True,
        )
        if run["csv_path"]:
            bar[2].download_button(
                "Download CSV", run["csv_path"].read_bytes(),
                file_name=run["csv_path"].name, mime="text/csv",
                key=f"ragas_dl_csv_{selected_stamp}", use_container_width=True,
            )

    rows = ragas_results.load_run(run["json_path"])
    if not rows:
        st.warning("This run's result file is empty or unreadable.")
        return

    df = pd.DataFrame(rows)
    present_metrics = [m for m in METRICS if m in df.columns]

    with st.container(border=True):
        st.markdown("**Average scores**")
        avg_cols = st.columns(len(present_metrics) or 1)
        for col, metric in zip(avg_cols, present_metrics):
            col.metric(metric.replace("_", " ").title(), f"{df[metric].mean():.2f}")

    tab_chart, tab_table, tab_detail = st.tabs(["Score chart", "Per-question results", "Full detail"])

    with tab_chart:
        if present_metrics:
            st.markdown(
                progress_rows([
                    (m.replace("_", " ").title(), f"{df[m].mean():.2f}", float(df[m].mean()), PRIMARY)
                    for m in present_metrics
                ]),
                unsafe_allow_html=True,
            )

    with tab_table:
        summary_cols = ["user_input"] + present_metrics
        summary_cols = [c for c in summary_cols if c in df.columns]
        display = df[summary_cols].rename(columns={
            "user_input": "Question",
            **{m: m.replace("_", " ").title() for m in present_metrics},
        })
        st.dataframe(display, use_container_width=True, hide_index=True)

    with tab_detail:
        st.caption("Response, reference, and retrieved contexts for each question.")
        for i, row in df.iterrows():
            with st.expander(f"Q{i + 1}. {row.get('user_input', '')}"):
                score_bits = [f"{m.replace('_', ' ').title()}: {row[m]:.2f}" for m in present_metrics if m in row]
                if score_bits:
                    st.caption(" · ".join(score_bits))
                st.write("**Response:**", row.get("response", ""))
                st.write("**Reference:**", row.get("reference", ""))
                contexts = row.get("retrieved_contexts") or []
                if isinstance(contexts, list) and contexts:
                    st.write("**Retrieved contexts:**")
                    for j, chunk in enumerate(contexts, start=1):
                        st.caption(f"[{j}] {chunk}")
