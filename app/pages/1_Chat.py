"""Chat with the agent as a store manager. Prepared test messages exercise every feature."""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from common import ROUTE_BADGE, approval_buttons, engine, page, render_run  # noqa: E402
from test_messages import TEST_MESSAGES  # noqa: E402

page("Chat", "💬")
st.title("💬 Chat with ResolveIQ")
st.caption("Describe a store IT problem in your own words. Each message runs the full agent graph; "
           "expand 'What the agent did' to see triage, tools, citations and guardrails.")

if "chat" not in st.session_state:
    st.session_state.chat = []          # list of {"role", "content", "outcome"}
    st.session_state.pending_text = ""  # text accumulated while the agent is asking for clarification
    st.session_state.chat_session = f"chat-{uuid.uuid4().hex[:12]}"  # one Langfuse session per conversation

with st.sidebar:
    st.markdown("#### Optional ticket fields")
    store_id = st.text_input("Store ID", placeholder="SW-0019")
    asset_id = st.text_input("Asset ID", placeholder="PRN-0019-P2")
    requester = st.text_input("Your name", value="Store Manager")
    st.markdown("#### Test messages")
    choice = st.selectbox("Pick one to send", ["—"] + [f"{m['id']} · {m['feature']}" for m in TEST_MESSAGES])
    if choice != "—":
        msg = next(m for m in TEST_MESSAGES if choice.startswith(m["id"] + " "))
        st.caption(f"Expected: {msg['expect']}")
        if st.button("Send this test message", type="primary"):
            st.session_state.queued = msg["message"]
    if st.button("Clear conversation"):
        st.session_state.chat, st.session_state.pending_text = [], ""
        st.session_state.chat_session = f"chat-{uuid.uuid4().hex[:12]}"
        st.rerun()

for i, m in enumerate(st.session_state.chat):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        out = m.get("outcome")
        if out is not None:
            if out.status == "awaiting_approval":
                resumed = approval_buttons(out, key=f"chat-{i}", session_id=st.session_state.chat_session)
                if resumed is not None:
                    m["outcome"] = resumed
                    m["content"] = (f"**{ROUTE_BADGE.get(resumed.route, resumed.route)}** · confidence "
                                    f"{resumed.state.get('confidence', 0):.2f} · human decision: "
                                    f"{'approved' if resumed.state['hitl']['decision']['approved'] else 'rejected'}\n\n"
                                    + (resumed.state.get("requester_message") or ""))
                    st.rerun()
            with st.expander("What the agent did"):
                render_run(out, show_message=False)

prompt = st.chat_input("e.g. The receipt printer at counter 2 is offline")
if st.session_state.get("queued"):
    prompt = st.session_state.pop("queued")

if prompt:
    st.session_state.chat.append({"role": "user", "content": prompt})
    text = (st.session_state.pending_text + "\n\nFollow-up: " + prompt) if st.session_state.pending_text else prompt
    with st.spinner("Agent working: triage → enrich → retrieve → route → resolve → guard…"):
        try:
            out = engine().run_text(text, source="chat", hitl_mode="interactive", session_id=st.session_state.chat_session,
                                    store_id=store_id or None,
                                    asset_id=asset_id or None, submitted_by=requester or None)
        except Exception as exc:  # noqa: BLE001
            st.session_state.chat.append({"role": "assistant", "content": f"⚠️ Error: {exc}"})
            st.rerun()
    route = out.state.get("route")
    st.session_state.pending_text = text if route == "needs_clarification" else ""
    if out.status == "awaiting_approval":
        content = (f"**{ROUTE_BADGE.get(route, route)}** · confidence {out.state.get('confidence', 0):.2f}\n\n"
                   "⏸ Before I reply, an L1 agent needs to approve this. Use the buttons below.")
    else:
        content = (f"**{ROUTE_BADGE.get(route, route)}** · confidence {out.state.get('confidence', 0):.2f}\n\n"
                   + (out.state.get("requester_message") or ""))
    st.session_state.chat.append({"role": "assistant", "content": content, "outcome": out})
    st.rerun()
