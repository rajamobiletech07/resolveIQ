"""Public API: run a ticket through the agent graph, pause for human approval, resume.

    engine = ResolveIQ()                       # or ResolveIQ(load_settings(overrides={"llm.provider": "mock"}))
    out = engine.run(ticket_dict)              # status: completed | awaiting_approval
    out = engine.resume(out.thread_id, approved=True, reviewer="Asha (L1)")

Tracing: each run is one Langfuse trace named `handle-ticket` (each resume is `resume-ticket`), rooted in an
`agent` observation whose input is the requester's message and whose output is the reply and route. Runs of the
same chat conversation (or the same approval thread) share a session_id; user_id is the store id.
"""
from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from resolveiq import __version__
from resolveiq.config import Settings
from resolveiq.graph import build_graph
from resolveiq.guardrails.input_guard import from_free_text
from resolveiq.observability import tracing
from resolveiq.schemas import HITLDecision
from resolveiq.services import Services, build_services


@dataclass
class RunOutcome:
    thread_id: str
    status: str                         # completed | awaiting_approval
    state: dict[str, Any]
    interrupt: dict[str, Any] | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    trace_id: str | None = None         # Langfuse trace of this run / resume (None when tracing is off)

    @property
    def route(self) -> str | None:
        return self.state.get("route")

    @property
    def trace_url(self) -> str | None:
        return tracing.trace_url(self.trace_id)


def _root_input(raw: dict[str, Any]) -> dict[str, Any]:
    """What a reviewer needs at a glance: the requester's message plus identifying fields (no contact data)."""
    keep = ("ticket_id", "subject", "description", "store_id", "asset_id", "category", "priority")
    return {k: raw.get(k) for k in keep if raw.get(k) not in (None, "")}


def _root_output(out: "RunOutcome") -> dict[str, Any]:
    s = out.state
    if out.status == "awaiting_approval":
        return {"status": "awaiting_approval", "reasons": (out.interrupt or {}).get("reasons"),
                "proposed_route": s.get("route")}
    return {"route": s.get("route"), "status": s.get("status"), "reply": s.get("requester_message")}


def _root_metadata(out: "RunOutcome") -> dict[str, Any]:
    s = out.state
    routing = s.get("routing") or {}
    calls = s.get("llm_calls", [])
    return {"proposed_route": s.get("proposed_route"), "decided_by": routing.get("decided_by"),
            "rule_hits": routing.get("rule_hits"), "confidence": s.get("confidence"),
            "category": (s.get("triage") or {}).get("category"),
            "priority": (s.get("escalation") or {}).get("priority") or (s.get("enrichment") or {}).get("priority_final"),
            "in_pilot_scope": routing.get("in_pilot_scope"),
            "guardrails_failed": [g["name"] for g in s.get("guardrails", []) if not g.get("passed")],
            "llm_providers": sorted({c["provider"] for c in calls}),
            "fallback_used": any(c["fallback_used"] for c in calls)}


class ResolveIQ:
    def __init__(self, settings: Settings | None = None, services: Services | None = None):
        self.svc = services or build_services(settings)
        self.settings = self.svc.settings
        tracing.init(self.settings)
        conn = sqlite3.connect(self.settings.observability.checkpoint_db, check_same_thread=False)
        self.checkpointer = SqliteSaver(conn)
        self.graph = build_graph(self.svc, self.checkpointer)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        # LangGraph itself is not traced via callbacks (that would dump the whole state per node);
        # nodes are traced explicitly with curated IO in graph.traced().
        return {"configurable": {"thread_id": thread_id}, "run_name": "resolveiq_ticket"}

    def _outcome(self, thread_id: str, trace_id: str | None = None) -> RunOutcome:
        snap = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        state = dict(snap.values)
        pending = [i.value for t in snap.tasks for i in (t.interrupts or [])]
        if pending:
            return RunOutcome(thread_id, "awaiting_approval", state, interrupt=pending[0], trace_id=trace_id)
        summary = {
            "route": state.get("route"), "proposed_route": state.get("proposed_route"),
            "confidence": state.get("confidence"), "status": state.get("status"),
            "priority": (state.get("escalation") or {}).get("priority") or (state.get("enrichment") or {}).get("priority_final"),
            "category": (state.get("triage") or {}).get("category"),
        }
        self.svc.audit.finish_run(thread_id, route=summary["route"], proposed_route=summary["proposed_route"],
                                  confidence=summary["confidence"], priority=summary["priority"],
                                  category=summary["category"], status=summary["status"] or "completed",
                                  summary=summary)
        return RunOutcome(thread_id, "completed", state, summary=summary, trace_id=trace_id)

    def _traced_invoke(self, *, trace_name: str, payload: Any, root_input: dict[str, Any], thread_id: str,
                       session_id: str | None, store_id: str | None, source: str, ticket_id: str,
                       environment: str | None) -> RunOutcome:
        with tracing.trace_attributes(
                trace_name=trace_name, session_id=session_id or thread_id, user_id=store_id or "unknown-store",
                tags=["resolveiq", source.split(":")[0]], version=__version__, environment=environment,
                metadata={"thread_id": thread_id, "ticket_id": ticket_id, "source": source}):
            with tracing.observation(trace_name, "agent", input=root_input) as root:
                self.graph.invoke(payload, self._config(thread_id))
                out = self._outcome(thread_id, trace_id=root.trace_id)
                root.update(output=_root_output(out), metadata=_root_metadata(out))
        if out.trace_id:
            self.svc.audit.event(thread_id, trace_name, "trace", ticket_id=ticket_id,
                                 payload={"langfuse_trace_id": out.trace_id})
        return out

    # ------------------------------------------------------------------ API
    def run(self, raw_ticket: dict[str, Any], *, source: str = "api", hitl_mode: str = "interactive",
            thread_id: str | None = None, session_id: str | None = None,
            environment: str | None = None) -> RunOutcome:
        """environment: Langfuse environment override for this run (e.g. "evaluation")."""
        thread_id = thread_id or f"run-{uuid.uuid4().hex[:12]}"
        ticket_id = str(raw_ticket.get("ticket_id"))
        self.svc.audit.start_run(thread_id, ticket_id, source)
        init = {"run_id": thread_id, "source": source, "hitl_mode": hitl_mode, "raw_ticket": raw_ticket,
                "session_id": session_id or thread_id,
                "guardrails": [], "trace": [], "llm_calls": [], "errors": []}
        return self._traced_invoke(trace_name="handle-ticket", payload=init, root_input=_root_input(raw_ticket),
                                   thread_id=thread_id, session_id=session_id, store_id=self._store_hint(raw_ticket),
                                   source=source, ticket_id=ticket_id, environment=environment)

    def run_text(self, message: str, *, source: str = "chat", hitl_mode: str = "interactive",
                 session_id: str | None = None, **fields: Any) -> RunOutcome:
        return self.run(from_free_text(message, **fields), source=source, hitl_mode=hitl_mode, session_id=session_id)

    def resume(self, thread_id: str, approved: bool, reviewer: str = "L1 agent", note: str = "",
               session_id: str | None = None) -> RunOutcome:
        decision = HITLDecision(approved=approved, reviewer=reviewer, note=note)
        before = self.graph.get_state({"configurable": {"thread_id": thread_id}}).values
        ticket = before.get("ticket") or {}
        reasons = [i.value.get("reasons") for t in self.graph.get_state(
            {"configurable": {"thread_id": thread_id}}).tasks for i in (t.interrupts or [])]
        out = self._traced_invoke(trace_name="resume-ticket", payload=Command(resume=decision.model_dump()),
                                  root_input={"ticket_id": ticket.get("ticket_id"), **decision.model_dump(),
                                              "approval_reasons": reasons[0] if reasons else None},
                                  thread_id=thread_id, session_id=session_id or before.get("session_id"),
                                  store_id=self._store_hint(ticket),
                                  source=before.get("source", "api"), ticket_id=str(ticket.get("ticket_id")),
                                  environment=None)
        # Human decision = feedback on the agent's proposal: score the trace that made the proposal.
        original = self._trace_id_for(thread_id, "handle-ticket")
        for tid in {original, out.trace_id} - {None}:
            tracing.score(tid, "human-approval", 1 if approved else 0, data_type="BOOLEAN",
                          comment=note or None, metadata={"reviewer": reviewer, "reasons": reasons[0] if reasons else None})
        return out

    def _store_hint(self, raw: dict[str, Any]) -> str | None:
        """Store id for Langfuse user_id: from the ticket, else from an asset/store id mentioned in free text."""
        if raw.get("store_id"):
            return raw["store_id"]
        from resolveiq.agents.context import ASSET_ID_RE, STORE_ID_RE

        text = f"{raw.get('subject') or ''} {raw.get('description') or ''}"
        asset = self.svc.data.get_asset(raw.get("asset_id") or (m.group(0) if (m := ASSET_ID_RE.search(text)) else None))
        if asset:
            return asset["store_id"]
        m = STORE_ID_RE.search(text)
        return m.group(0) if m else None

    def _trace_id_for(self, thread_id: str, trace_name: str) -> str | None:
        df = self.svc.audit.events_df(thread_id)
        rows = df[(df["kind"] == "trace") & (df["node"] == trace_name)]
        if rows.empty:
            return None
        import json

        return json.loads(rows.iloc[0]["payload"]).get("langfuse_trace_id")

    def get(self, thread_id: str) -> RunOutcome:
        return self._outcome(thread_id)

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()
