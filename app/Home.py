"""ResolveIQ — Streamlit home. Run with: uv run streamlit run app/Home.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from common import base_services, engine, page  # noqa: E402

page("Home", "🛠️")
st.title("ServeWell ResolveIQ")
st.markdown(
    "An **agentic L1 IT-support copilot** running on a locally simulated phData Intelligence Platform. "
    "It triages store incidents, enriches them from asset/SLA/ticket data, grounds answers in the runbooks, "
    "guides the store or hands a complete package to L2 — with guardrails, human approval and a full audit trail.")

svc = base_services()
c = st.columns(4)
stats = svc.kb.stats()
c[0].metric("Tickets in dataset", len(svc.data.tickets))
c[1].metric("KB documents / chunks", f"{stats.get('documents', 0)} / {stats.get('chunks', 0)}")
c[2].metric("Stores / assets", f"{len(svc.data.query('select * from stores'))} / {len(svc.data.query('select * from assets'))}")
c[3].metric("Pilot scope", ", ".join(svc.settings.pilot.deep_categories))

st.subheader("How a ticket flows")
st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica", fontsize=11];
  in [label="Ticket / chat"]; ig [label="0 Input Guard\\nschema · injection · leakage", fillcolor="#fdecea"];
  tr [label="1 Triage Agent\\n(LLM fast)"]; en [label="2 Enrichment\\nDuckDB tools", fillcolor="#e8f5e9"];
  rt [label="3 Retrieval\\nQdrant hybrid", fillcolor="#e8f5e9"]; ro [label="4 Decision Router\\nSOP rules → LLM"];
  rs [label="5a Resolution\\n(grounded steps)"]; es [label="5b Escalation\\n(SOP package)"];
  cl [label="5c Clarify"]; rd [label="5d Redirect"]; og [label="6 Output Guard\\ngrounding · policy · confidence", fillcolor="#fdecea"];
  hi [label="7 HITL Gate\\napprove / reject", fillcolor="#fff4e0"]; ac [label="8 Action & Comms\\nITSM · notify · reply", fillcolor="#e8f5e9"];
  in->ig->tr->en->rt->ro; ro->rs [label="L1"]; ro->es [label="L2"]; ro->cl; ro->rd; rs->og; og->hi; og->es [label="downgrade", style=dashed];
  es->hi; hi->ac; hi->es [label="rejected", style=dashed]; cl->ac; rd->ac; }
""")

st.subheader("Platform status")
st.dataframe(engine().svc.llm.status(), hide_index=True, use_container_width=True)
cols = st.columns([1, 3])
if cols[0].button("Rebuild KB index"):
    with st.spinner("Embedding the knowledge base…"):
        st.json(svc.kb.build(force=True))
        svc.kb._client = None
cols[1].caption(f"KB index mode: **{stats.get('mode')}** · up to date: {stats.get('up_to_date')} · "
                f"dataset: `{svc.settings.dataset_dir}`")

st.subheader("Pages")
st.markdown("""
- **💬 Chat** — talk to the agent like a store manager; try the prepared test messages.
- **🎫 Ticket Runner** — run any dataset ticket or pasted JSON and inspect every step, guardrail and citation.
- **✅ Approvals** — the human-in-the-loop queue (automations, P1 paging, low-confidence answers).
- **🗂️ ITSM & Audit** — what the agent wrote back, who was notified, and the full audit log.
- **📊 Evals** — routing, escalation, retrieval, grounding and chaos-ticket metrics against the labels.
- **📦 Batch** — upload unseen tickets (e.g. the panel's test cases) and download results.
""")
