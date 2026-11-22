"""Human-in-the-loop approval queue."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from common import engine, page  # noqa: E402

page("Approvals", "✅")
st.title("✅ Approval queue")
st.caption("Runs paused by the HITL gate: automations, P1 on-call paging, low-confidence or out-of-pilot answers, "
           "and injection-flagged tickets. Decisions resume the paused graph from its checkpoint.")
eng = engine()
pending = eng.svc.itsm.pending_approvals()
if not pending:
    st.success("Nothing waiting for approval.")
for p in pending:
    proposal = json.loads(p["proposal"])
    with st.container(border=True):
        st.markdown(f"**{p['ticket_id']}** · thread `{p['thread_id']}` · {p['created_at']}")
        st.markdown(f"Reasons: `{', '.join(json.loads(p['reasons']))}` · route **{proposal.get('route')}** · "
                    f"priority {proposal.get('priority')} · confidence {proposal.get('confidence')}")
        if proposal.get("automation"):
            st.markdown(f"Automation: `{proposal['automation']}`")
        if proposal.get("steps"):
            st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(proposal["steps"], 1)))
        if proposal.get("escalation_summary"):
            st.markdown(f"Escalation: {proposal['escalation_summary']}")
        c = st.columns([2, 3, 1, 1])
        reviewer = c[0].text_input("Reviewer", "L1 agent", key=f"r{p['thread_id']}")
        note = c[1].text_input("Note", key=f"n{p['thread_id']}")
        if c[2].button("Approve", key=f"a{p['thread_id']}", type="primary"):
            out = eng.resume(p["thread_id"], True, reviewer, note)
            st.toast(f"{p['ticket_id']}: approved → {out.route}")
            st.rerun()
        if c[3].button("Reject", key=f"j{p['thread_id']}"):
            out = eng.resume(p["thread_id"], False, reviewer, note)
            st.toast(f"{p['ticket_id']}: rejected → {out.route}")
            st.rerun()

st.subheader("Recent decisions")
st.dataframe(eng.svc.itsm.df("approvals"), hide_index=True, use_container_width=True)
