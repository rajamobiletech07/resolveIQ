"""Run a dataset ticket, pasted JSON or an uploaded file, and inspect every step."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from common import approval_buttons, engine, page, render_run  # noqa: E402

page("Ticket Runner", "🎫")
st.title("🎫 Ticket Runner")
eng = engine()
data = eng.svc.data
labels = data.labels()
index = {r["ticket_id"]: r for r in data.train_index()}

src = st.radio("Input", ["Dataset ticket", "Paste JSON", "Upload JSON"], horizontal=True)
raw = None
if src == "Dataset ticket":
    c1, c2, c3 = st.columns(3)
    cats = sorted({t.get("category") for t in data.tickets.values() if t.get("category")})
    cat = c1.selectbox("Category", ["All"] + cats, index=(["All"] + cats).index("Printers") if "Printers" in cats else 0)
    kind = c2.selectbox("Type", ["All", "Labeled", "Chaos (unlabeled)"])
    ids = [tid for tid, t in sorted(data.tickets.items())
           if (cat == "All" or t.get("category") == cat)
           and (kind == "All" or (kind == "Labeled" and tid in labels)
                or (kind.startswith("Chaos") and index.get(tid, {}).get("chaos_type")))]
    tid = c3.selectbox("Ticket", ids, format_func=lambda i: f"{i} · {data.tickets[i]['subject'][:60]}"
                       + (f" · [{index[i]['chaos_type']}]" if index.get(i, {}).get("chaos_type") else ""))
    if tid:
        raw = data.get_ticket(tid)
        with st.expander("Ticket JSON (resolution_notes/status are withheld from the agent)"):
            st.json(raw)
elif src == "Paste JSON":
    txt = st.text_area("Ticket JSON", height=220, value=json.dumps({
        "ticket_id": "INC-90001", "store_id": "SW-0019", "priority": "P3", "category": "Printers",
        "subject": "Receipt printer offline", "description": "Receipt printer PRN-0019-P2 shows offline since 12:10.",
        "asset_id": "PRN-0019-P2", "system_version": "EpsonTM-T88VI v1.12"}, indent=1))
    try:
        raw = json.loads(txt)
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON: {exc}")
else:
    up = st.file_uploader("Ticket JSON file", type="json")
    if up:
        raw = json.loads(up.read())

mode = st.radio("Human-in-the-loop", ["interactive", "auto_approve", "auto_reject"], horizontal=True,
                help="interactive pauses for your decision; auto modes are for quick demos")
if st.button("▶ Run agent", type="primary", disabled=raw is None):
    with st.spinner("Running…"):
        st.session_state.runner_out = eng.run(raw, source="ticket_runner", hitl_mode=mode)

out = st.session_state.get("runner_out")
if out:
    if out.status == "awaiting_approval":
        resumed = approval_buttons(out, key="runner")
        if resumed:
            st.session_state.runner_out = resumed
            st.rerun()
    render_run(out)
    tid = (out.state.get("ticket") or {}).get("ticket_id")
    if tid in labels:
        lab = labels[tid]
        ok = out.state.get("proposed_route") == lab["correct_routing"]
        st.subheader("Ground-truth label (not visible to the agent)")
        st.markdown(f"{'✅' if ok else '❌'} expected **{lab['correct_routing']}**, agent proposed "
                    f"**{out.state.get('proposed_route')}**")
        st.json({k: lab[k] for k in ("relevant_kb_docs", "should_escalate", "escalation_reason",
                                     "correct_resolution_summary", "evaluator_notes")}, expanded=1)
