"""Batch-run unseen tickets (e.g. the panel's test cases)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from common import engine, page  # noqa: E402

page("Batch", "📦")
st.title("📦 Batch run — unseen tickets")
st.caption("Upload one or more ticket JSON files (one ticket per file, or a JSON array). Missing fields are fine: "
           "the agent asks for clarification when it cannot act.")
files = st.file_uploader("Ticket JSON files", type="json", accept_multiple_files=True)
mode = st.radio("Human approvals during batch", ["auto_reject", "auto_approve"], horizontal=True,
                help="auto_reject is the safe default: no automation runs without a person")
if st.button("Run batch", type="primary", disabled=not files):
    tickets = []
    for f in files:
        data = json.loads(f.read())
        tickets.extend(data if isinstance(data, list) else [data])
    rows, bar = [], st.progress(0.0)
    for i, t in enumerate(tickets, 1):
        bar.progress(i / len(tickets), f"{i}/{len(tickets)} {t.get('ticket_id', '')}")
        out = engine().run(t, source="batch", hitl_mode=mode)
        s = out.state
        rows.append({"ticket_id": (s.get("ticket") or {}).get("ticket_id"), "route": s.get("route"),
                     "confidence": s.get("confidence"), "category": (s.get("triage") or {}).get("category"),
                     "priority": (s.get("escalation") or {}).get("priority") or (s.get("enrichment") or {}).get("priority_final"),
                     "rules": ",".join((s.get("routing") or {}).get("rule_hits", [])),
                     "guardrails_failed": ",".join(g["name"] for g in s.get("guardrails", []) if not g.get("passed")),
                     "reply": s.get("requester_message")})
    st.session_state.batch = pd.DataFrame(rows)
if "batch" in st.session_state:
    df = st.session_state.batch
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.bar_chart(df["route"].value_counts())
    st.download_button("Download CSV", df.to_csv(index=False), "resolveiq_batch_results.csv", "text/csv")
