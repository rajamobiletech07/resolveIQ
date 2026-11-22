"""What the agent wrote to the (simulated) ITSM and the full audit trail."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from common import engine, page  # noqa: E402

page("ITSM & Audit", "🗂️")
st.title("🗂️ ITSM write-backs & audit log")
eng = engine()
itsm, audit = eng.svc.itsm, eng.svc.audit

t = st.tabs(["Tickets", "Comments", "Notifications", "Automation runs", "Runs (audit)", "Events (audit)"])
with t[0]:
    st.dataframe(itsm.df("tickets").drop(columns=["payload"]), hide_index=True, use_container_width=True)
with t[1]:
    st.dataframe(itsm.df("comments"), hide_index=True, use_container_width=True)
with t[2]:
    st.dataframe(itsm.df("notifications"), hide_index=True, use_container_width=True)
with t[3]:
    st.dataframe(itsm.df("automation_runs"), hide_index=True, use_container_width=True)
with t[4]:
    runs = audit.runs_df()
    st.dataframe(runs, hide_index=True, use_container_width=True)
    if len(runs):
        c = st.columns(4)
        done = runs[runs["status"] != "running"]
        c[0].metric("Runs", len(runs))
        c[1].metric("Median latency (s)", f"{(done['duration_ms'].median() or 0) / 1000:.1f}" if len(done) else "—")
        c[2].metric("Fallback used", f"{100 * done['fallback_used'].fillna(0).mean():.0f}%" if len(done) else "—")
        c[3].metric("Total cost (USD)", f"{done['cost_usd'].fillna(0).sum():.4f}")
with t[5]:
    run_id = st.selectbox("Filter by run", ["(latest 500 events)"] + list(audit.runs_df()["run_id"]))
    df = audit.events_df(None if run_id.startswith("(") else run_id)
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.caption("Payloads are PII-masked (phone numbers, names, e-mails).")
