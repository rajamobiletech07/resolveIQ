"""Shared Streamlit helpers: cached engines (one per provider, sharing the platform services) and run rendering."""
from __future__ import annotations

import dataclasses
import json
from typing import Any

import pandas as pd
import streamlit as st

from resolveiq.config import load_settings
from resolveiq.engine import ResolveIQ, RunOutcome
from resolveiq.llm.provider import LLMGateway
from resolveiq.services import Services, build_services

PROVIDERS = ["openai", "groq", "mock"]
ROUTE_BADGE = {"l1_guided": "🟢 L1 guided", "l1_self_service": "🟢 L1 self-service", "l2_escalation": "🟠 L2 escalation",
               "needs_clarification": "🔵 Needs clarification", "non_it": "⚪ Non-IT (redirected)"}


def page(title: str, icon: str = "🛠️") -> None:
    st.set_page_config(page_title=f"ResolveIQ · {title}", page_icon=icon, layout="wide")
    st.sidebar.markdown("### ServeWell **ResolveIQ**\nL1 IT-support agent suite · POC")
    if "provider" not in st.session_state:
        st.session_state.provider = load_settings().llm.provider
    st.session_state.provider = st.sidebar.selectbox(
        "LLM provider (primary)", PROVIDERS, index=PROVIDERS.index(st.session_state.provider),
        help="openai = primary in settings.yaml; groq = free fallback; mock = offline, no keys needed")
    eng = engine()
    from resolveiq.observability import tracing
    if tracing.enabled():
        st.sidebar.caption("✅ tracing: **Langfuse** — every run is traced (PII masked)")
    else:
        st.sidebar.caption("⚪ tracing: Langfuse off (no LANGFUSE_* keys)")
    status = eng.svc.llm.status()
    for row in status:
        st.sidebar.caption(f"{'✅' if row['ready'] else '⚠️'} {row['role']}: **{row['provider']}** — {row['detail']}")
    if not any(r["ready"] for r in status):
        st.sidebar.warning("No LLM provider is ready, so every ticket takes the safe default (L2 escalation). "
                           "Add keys to `.env` and model names to `config/settings.yaml`, or pick **mock** to try "
                           "the full flow offline.")


@st.cache_resource(show_spinner="Loading data, KB index and embedding models (first time ~20 s)…")
def base_services() -> Services:
    svc = build_services(load_settings())
    svc.kb._ensure_loaded()
    svc.kb._models()
    return svc


@st.cache_resource(show_spinner=False)
def _engine(provider: str) -> ResolveIQ:
    base = base_services()
    settings = load_settings(overrides={"llm.provider": provider})
    svc = dataclasses.replace(base, settings=settings, llm=LLMGateway(settings, base.audit))
    return ResolveIQ(services=svc)


def engine() -> ResolveIQ:
    return _engine(st.session_state.get("provider", "openai"))


# ----------------------------------------------------------------------------- rendering
def render_trace(state: dict[str, Any]) -> None:
    for i, t in enumerate(state.get("trace", []), 1):
        st.markdown(f"**{i}. {t['node']}** — {t['summary']}")
        if t.get("data") is not None:
            with st.expander("details", expanded=False):
                st.json(t["data"], expanded=1)


def render_guardrails(state: dict[str, Any]) -> None:
    rows = state.get("guardrails", [])
    if not rows:
        st.caption("no guardrail results")
        return
    df = pd.DataFrame(rows)[["stage", "name", "passed", "detail", "action"]]
    df["passed"] = df["passed"].map({True: "✅", False: "❌"})
    st.dataframe(df, hide_index=True, use_container_width=True)


def render_run(out: RunOutcome, *, show_message: bool = True) -> None:
    s = out.state
    routing, enr, tri = s.get("routing") or {}, s.get("enrichment") or {}, s.get("triage") or {}
    c = st.columns(5)
    c[0].metric("Route", ROUTE_BADGE.get(s.get("route"), s.get("route") or "—"))
    c[1].metric("Confidence", f"{s.get('confidence', 0):.2f}")
    c[2].metric("Priority", f"{enr.get('priority_original') or '—'} → {(s.get('escalation') or {}).get('priority') or enr.get('priority_final') or '—'}")
    c[3].metric("Category", tri.get("category", "—"))
    c[4].metric("Decided by", routing.get("decided_by", "—"))
    if out.trace_url:
        st.markdown(f"🔎 [Open this run's trace in Langfuse]({out.trace_url}) · session `{s.get('session_id')}`")
    if out.status == "awaiting_approval":
        st.warning(f"⏸ Waiting for human approval — reasons: {', '.join(out.interrupt['reasons'])}")
    tabs = st.tabs(["Requester reply", "Agent trace", "Guardrails", "Knowledge used", "Context & SLA",
                    "Escalation package", "Work note / ITSM", "LLM calls", "Raw state"])
    with tabs[0]:
        if show_message and s.get("requester_message"):
            st.markdown(s["requester_message"])
        elif out.status == "awaiting_approval":
            st.info("The reply is sent after the human decision.")
            st.json(out.interrupt.get("proposal", {}))
    with tabs[1]:
        render_trace(s)
    with tabs[2]:
        render_guardrails(s)
    with tabs[3]:
        st.caption(f"query: {s.get('retrieval_query', '')}")
        cited = {st_["citation"] for st_ in (s.get("guidance") or {}).get("steps", [])}
        for ch in s.get("retrieved", []):
            mark = "📌 cited · " if ch["chunk_id"] in cited else ""
            with st.expander(f"{mark}{ch['chunk_id']} · cosine {ch['dense_score']:.2f}"):
                st.markdown(ch["text"][:3000])
    with tabs[4]:
        st.json({k: enr.get(k) for k in ("store", "asset", "asset_found", "asset_matches_category", "known_bug",
                                         "warranty_active", "priority_reasons", "sla", "recurring_count_30d",
                                         "similar_tickets", "related_tickets", "flags")}, expanded=1)
    with tabs[5]:
        st.json(s.get("escalation") or {"info": "not escalated"}, expanded=2)
    with tabs[6]:
        st.code(s.get("work_note") or "—", language="text")
        st.write(s.get("actions") or [])
    with tabs[7]:
        st.dataframe(pd.DataFrame(s.get("llm_calls", [])), hide_index=True, use_container_width=True)
        if s.get("errors"):
            st.error("\n\n".join(s["errors"]))
    with tabs[8]:
        st.code(json.dumps(s, indent=1, default=str)[:60000], language="json")


def approval_buttons(out: RunOutcome, key: str, session_id: str | None = None) -> RunOutcome | None:
    """Approve / reject controls for a paused run. Returns the resumed outcome when clicked."""
    prop = out.interrupt.get("proposal", {})
    st.markdown(f"**Human approval needed** — {', '.join(out.interrupt['reasons'])}")
    if prop.get("automation"):
        st.markdown(f"Proposed automation: `{prop['automation']}`")
    if prop.get("steps"):
        st.markdown("Proposed steps:\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(prop["steps"], 1)))
    if prop.get("escalation_summary"):
        st.markdown(f"Escalation: {prop['escalation_summary']}")
    reviewer = st.text_input("Reviewer", value="L1 agent", key=f"rev-{key}")
    note = st.text_input("Note (optional)", key=f"note-{key}")
    c1, c2 = st.columns(2)
    if c1.button("✅ Approve", key=f"ok-{key}", type="primary"):
        return engine().resume(out.thread_id, approved=True, reviewer=reviewer, note=note, session_id=session_id)
    if c2.button("❌ Reject", key=f"no-{key}"):
        return engine().resume(out.thread_id, approved=False, reviewer=reviewer, note=note, session_id=session_id)
    return None
