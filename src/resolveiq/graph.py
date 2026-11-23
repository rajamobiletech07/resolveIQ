"""LangGraph wiring: a supervised workflow of specialist nodes.

  input_guard → triage → recall_memory → enrich → retrieve → router ─┬─ l1_* ───────────► resolve → output_guard ─┬─► hitl_gate → act
                                                     ├─ l2_escalation ──► escalate ───────────────┘│      │
                                                     ├─ needs_clarification ► clarify ──────────────┼──────┤ (rejected
                                                     └─ non_it ──────────► redirect ────────────────┘      │  review →
                                            output_guard downgrade ─► escalate                              │  escalate)

Every node runs inside a Langfuse observation with a stable, verb-first name, the most specific observation
type, and curated input/output (see observability/tracing.py). Names are an API for evaluators and dashboards:
keep them stable.
"""
from __future__ import annotations

from typing import Any, Callable

from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph

from resolveiq.agents.action import after_hitl, make_act, make_hitl_gate
from resolveiq.agents.context import make_enrich, make_retrieve, retrieval_request
from resolveiq.agents.intake import make_input_guard, make_triage
from resolveiq.agents.memory_nodes import make_recall_memory, make_update_memory
from resolveiq.agents.resolution import (make_clarify, make_escalate, make_output_guard, make_redirect,
                                         make_resolve)
from resolveiq.agents.router import make_router
from resolveiq.agents.state import AgentState
from resolveiq.observability import tracing
from resolveiq.services import Services

ROUTE_TO_NODE = {"l1_guided": "resolve", "l1_self_service": "resolve", "l2_escalation": "escalate",
                 "needs_clarification": "clarify", "non_it": "redirect"}


def _after_input(state: AgentState) -> str:
    return "triage" if state.get("ticket") and not state.get("clarification") else "act"


def _after_router(state: AgentState) -> str:
    return ROUTE_TO_NODE[state["route"]]


def _after_output_guard(state: AgentState) -> str:
    return "escalate" if state["route"] == "l2_escalation" else "hitl_gate"


# ----------------------------------------------------------------------------- curated node IO for traces
def _t(s: AgentState) -> dict[str, Any]:
    return s.get("ticket") or {}


def _pick(d: dict[str, Any] | None, *keys: str) -> dict[str, Any]:
    return {k: (d or {}).get(k) for k in keys if (d or {}).get(k) not in (None, "", [])}


NODE_TRACE: dict[str, dict[str, Any]] = {
    "input_guard": {
        "name": "check-input", "type": "guardrail",
        "in": lambda s: _pick(s.get("raw_ticket"), "ticket_id", "subject", "description"),
        "out": lambda s, o: {"usable": bool((o.get("ticket") or {}).get("description") or (o.get("ticket") or {}).get("subject")),
                             "prompt_injection": o.get("injection_detected"),
                             "withheld_fields": list((o.get("withheld") or {}).keys()),
                             "failed_checks": [g["name"] for g in o.get("guardrails", []) if not g["passed"]]}},
    "triage": {
        "name": "triage-ticket", "type": "agent",
        "in": lambda s: {**_pick(_t(s), "subject", "description"), "reported_category": _t(s).get("category")},
        "out": lambda s, o: _pick(o.get("triage"), "category", "subcategory", "summary", "is_it_issue", "is_vague",
                                  "sentiment", "error_codes", "steps_already_tried", "customer_requests_escalation",
                                  "mentions_prior_fix", "category_corrected", "confidence", "source")},
    "recall_memory": {
        "name": "recall-store-memory", "type": "retriever",
        "in": lambda s: {"store_id": s.get("store_id"), "query": f"{_t(s).get('subject', '')} {(s.get('triage') or {}).get('summary', '')}",
                         "category": (s.get("triage") or {}).get("category")},
        "out": lambda s, o: {k: v for k, v in (o.get("memory") or {}).items() if k in (
            "enabled", "reason", "repeat_issue")} | {
            "facts": [f["text"] for f in (o.get("memory") or {}).get("facts", [])],
            "episodes": [{k: e.get(k) for k in ("ticket_id", "date", "route", "summary", "relevance")}
                         for e in (o.get("memory") or {}).get("episodes", [])]}},
    "update_memory": {
        "name": "update-store-memory", "type": "chain",
        "in": lambda s: {"store_id": (s.get("memory") or {}).get("store_id"), "route": s.get("route")},
        "out": lambda s, o: o.get("memory_update") or {"skipped": True}},
    "enrich": {
        "name": "enrich-ticket", "type": "chain",
        "in": lambda s: {**_pick(_t(s), "store_id", "asset_id", "system_version", "priority"),
                         "category": (s.get("triage") or {}).get("category")},
        "out": lambda s, o: {**_pick(o.get("enrichment"), "store_type", "asset_found", "asset_matches_category",
                                     "system_known", "known_bug", "warranty_active", "priority_original",
                                     "priority_final", "recurring_count_30d", "l1_history_entries", "flags"),
                             "sla_first_response_minutes": (o.get("enrichment") or {}).get("sla", {}).get("first_response_minutes")}},
    "retrieve": {
        "name": "search-knowledge-base", "type": "retriever",
        "in": lambda s: dict(zip(("query", "category_filter"), retrieval_request(s))),
        "out": lambda s, o: [{"chunk_id": c["chunk_id"], "doc_type": c["doc_type"], "cosine": c["dense_score"],
                              "rrf": round(c["score"], 3), "text": c["text"][:300]} for c in o.get("retrieved", [])]},
    "router": {
        "name": "route-ticket", "type": "agent",
        "in": lambda s: {**_pick(s.get("triage"), "category", "is_it_issue", "is_vague", "steps_already_tried"),
                         **_pick(s.get("enrichment"), "priority_final", "l1_history_entries", "flags"),
                         "top_kb_cosine": (s.get("retrieved") or [{}])[0].get("dense_score")},
        "out": lambda s, o: {**_pick(o.get("routing"), "route", "decided_by", "rule_hits", "reasons", "in_pilot_scope"),
                             "confidence": o.get("confidence")}},
    "resolve": {
        "name": "guide-resolution", "type": "agent",
        "in": lambda s: {"route": s.get("route"), "category": (s.get("triage") or {}).get("category"),
                         "kb_chunks": [c["chunk_id"] for c in s.get("retrieved", [])]},
        "out": lambda s, o: o.get("guidance") or {"guidance": None}},
    "output_guard": {
        "name": "check-output", "type": "chain",
        "in": lambda s: {"draft_steps": len((s.get("guidance") or {}).get("steps", [])),
                         "automation": (s.get("guidance") or {}).get("automation_id")},
        "out": lambda s, o: {"route": o.get("route", s.get("route")), "confidence": o.get("confidence"),
                             "grounded_steps": len((o.get("guidance") or {}).get("steps", [])),
                             "failed_checks": [g["name"] for g in o.get("guardrails", []) if not g["passed"]]}},
    "escalate": {
        "name": "escalate-ticket", "type": "agent",
        "in": lambda s: {"reasons": (s.get("routing") or {}).get("reasons"),
                         "priority": (s.get("enrichment") or {}).get("priority_final")},
        "out": lambda s, o: _pick(o.get("escalation"), "executive_summary", "suspected_cause", "priority", "notify",
                                  "missing_fields", "recommended_l2_actions")},
    "clarify": {
        "name": "request-clarification", "type": "agent",
        "in": lambda s: _pick(_t(s), "subject", "description"),
        "out": lambda s, o: o.get("clarification")},
    "redirect": {
        "name": "redirect-non-it", "type": "tool",
        "in": lambda s: _pick(_t(s), "subject"),
        "out": lambda s, o: o.get("redirect")},
    "hitl_gate": {
        "name": "await-human-approval", "type": "span",
        "in": lambda s: {"route": s.get("route"), "confidence": s.get("confidence"),
                         "automation": (s.get("guidance") or {}).get("automation_id")},
        "out": lambda s, o: o.get("hitl") or s.get("hitl") or {"required": False}},
    "act": {
        "name": "apply-actions", "type": "chain",
        "in": lambda s: {"route": s.get("route"), "hitl_decision": (s.get("hitl") or {}).get("decision")},
        "out": lambda s, o: {"status": o.get("status"), "actions": [a["name"] for a in o.get("actions", [])],
                             "requester_message": o.get("requester_message")}},
}


def traced(node: str, fn: Callable[[AgentState], dict[str, Any]]) -> Callable[[AgentState], dict[str, Any]]:
    spec = NODE_TRACE[node]

    def wrapper(state: AgentState) -> dict[str, Any]:
        if not tracing.enabled():
            return fn(state)
        paused: GraphInterrupt | None = None
        with tracing.observation(spec["name"], spec["type"], input=spec["in"](state),
                                 metadata={"graph_node": node}) as obs:
            try:
                out = fn(state)
            except GraphInterrupt as exc:  # HITL pause is control flow, not an error
                obs.update(output={"status": "paused_for_human_approval"})
                paused = exc
            else:
                extra: dict[str, Any] = {}
                if out.get("errors"):
                    extra = {"level": "WARNING", "status_message": "; ".join(out["errors"])[:500]}
                obs.update(output=spec["out"](state, out), **extra)
        if paused is not None:
            raise paused
        return out

    wrapper.__name__ = node
    return wrapper


def build_graph(svc: Services, checkpointer: Any = None) -> Any:
    makers = {
        "input_guard": make_input_guard, "triage": make_triage, "recall_memory": make_recall_memory,
        "enrich": make_enrich, "retrieve": make_retrieve,
        "router": make_router, "resolve": make_resolve, "output_guard": make_output_guard,
        "escalate": make_escalate, "clarify": make_clarify, "redirect": make_redirect,
        "hitl_gate": make_hitl_gate, "act": make_act, "update_memory": make_update_memory,
    }
    g = StateGraph(AgentState)
    for name, make in makers.items():
        g.add_node(name, traced(name, make(svc)))

    g.add_edge(START, "input_guard")
    g.add_conditional_edges("input_guard", _after_input, ["triage", "act"])
    g.add_edge("triage", "recall_memory")
    g.add_edge("recall_memory", "enrich")
    g.add_edge("enrich", "retrieve")
    g.add_edge("retrieve", "router")
    g.add_conditional_edges("router", _after_router, ["resolve", "escalate", "clarify", "redirect"])
    g.add_edge("resolve", "output_guard")
    g.add_conditional_edges("output_guard", _after_output_guard, ["escalate", "hitl_gate"])
    g.add_edge("escalate", "hitl_gate")
    g.add_edge("clarify", "act")
    g.add_edge("redirect", "act")
    g.add_conditional_edges("hitl_gate", after_hitl, ["escalate", "act"])
    g.add_edge("act", "update_memory")
    g.add_edge("update_memory", END)
    return g.compile(checkpointer=checkpointer)
