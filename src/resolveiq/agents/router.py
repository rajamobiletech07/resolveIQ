"""Node 4: Decision Router. Deterministic SOP rules first; the LLM decides only the cases the
rules leave open; any LLM failure falls back to the safe default (L2 escalation)."""
from __future__ import annotations

from typing import Any, Callable

from resolveiq.agents.prompts import ROUTER_SYSTEM, dumps, ticket_block
from resolveiq.agents.state import AgentState, llm_meta
from resolveiq.guardrails.confidence import combine
from resolveiq.llm.provider import LLMUnavailable
from resolveiq.observability.tracing import traced_call
from resolveiq.rules.sop_rules import evaluate_routing_rules
from resolveiq.schemas import Enrichment, LLMRouteDecision, RoutingDecision, Ticket, TriageResult
from resolveiq.services import Services


def in_pilot(svc: Services, triage: dict[str, Any], ticket: dict[str, Any]) -> bool:
    p = svc.settings.pilot
    subs = {triage.get("subcategory"), ticket.get("subcategory")}
    return triage.get("category") in p.deep_categories or bool(subs & set(p.deep_subcategories))


def make_router(svc: Services) -> Callable[[AgentState], dict[str, Any]]:
    def router(state: AgentState) -> dict[str, Any]:
        ticket_d, tri_d, enr_d = state["ticket"], state["triage"], state["enrichment"]
        ticket = Ticket.model_validate(ticket_d)
        tri = TriageResult.model_validate({k: v for k, v in tri_d.items() if k != "source"})
        enr = Enrichment.model_validate({k: v for k, v in enr_d.items() if k in Enrichment.model_fields})
        retrieved = state.get("retrieved", [])
        top_dense = retrieved[0]["dense_score"] if retrieved else 0.0
        pilot = in_pilot(svc, tri_d, ticket_d)
        calls, errors = [], []
        with svc.audit.node(state["run_id"], "router", ticket.ticket_id) as log:
            rules = traced_call("apply-sop-rules", "tool",
                                {"is_it_issue": tri.is_it_issue, "is_vague": tri.is_vague,
                                 "steps_already_tried": len(tri.steps_already_tried),
                                 "l1_history_entries": enr.l1_history_entries, "priority": enr.priority_final,
                                 "system_known": enr.system_known},
                                lambda: evaluate_routing_rules(ticket, tri, enr, state.get("memory")),
                                lambda r: {"forced_route": r.forced_route, "rule_hits": r.hits, "reasons": r.reasons})
            if rules.forced_route:
                route, router_conf, decided_by = rules.forced_route, 0.9, "rule"
                reasons = rules.reasons
            else:
                evidence = {
                    "triage": tri.model_dump(),
                    "asset": enr.asset, "asset_found": enr.asset_found, "known_bug": enr.known_bug,
                    "priority": enr.priority_final, "ticket_history_entries": enr.l1_history_entries,
                    "recurring_same_category_30d": enr.recurring_count_30d,
                    "similar_resolved_tickets": enr.similar_tickets,
                    "kb_matches": [{"chunk_id": c["chunk_id"], "cosine": c["dense_score"]} for c in retrieved],
                    "flags": enr.flags,
                    "store_memory": {k: (state.get("memory") or {}).get(k) for k in ("facts", "episodes")}
                    if (state.get("memory") or {}).get("enabled") else None,
                }
                try:
                    res = svc.llm.structured(
                        task="route", tier="reasoning", schema=LLMRouteDecision, system=ROUTER_SYSTEM,
                        user=f"{ticket_block(ticket_d)}\n<evidence>\n{dumps(evidence)}\n</evidence>",
                        context={"triage": tri_d, "enrichment": enr_d, "top_dense": top_dense},
                        run_id=state["run_id"], ticket_id=ticket.ticket_id)
                    dec: LLMRouteDecision = res.value
                    calls.append(llm_meta(res, "route"))
                    route, router_conf, decided_by, reasons = dec.route, dec.confidence, "llm", [dec.reason]
                except LLMUnavailable as exc:
                    errors.append(str(exc))
                    route, router_conf, decided_by = "l2_escalation", 0.5, "safe_default"
                    reasons = ["LLM unavailable on all providers — safe default: escalate to L2 with enrichment."]
            flags = list(enr.flags)
            confidence, detail = combine(tri.confidence, router_conf, top_dense, flags)
            decision = RoutingDecision(route=route, confidence=confidence, reasons=reasons, rule_hits=rules.hits,
                                       decided_by=decided_by, in_pilot_scope=pilot)
            log.update({"route": route, "decided_by": decided_by, "rule_hits": rules.hits, "confidence": confidence})
        return {
            "routing": decision.model_dump() | {"other_rule_reasons": rules.reasons[1:] if rules.forced_route else rules.reasons},
            "proposed_route": route, "route": route,
            "confidence": confidence, "confidence_detail": detail,
            "llm_calls": calls, "errors": errors,
            "trace": [{"node": "Decision Router",
                       "summary": f"route **{route}** by {decided_by} · confidence {confidence:.2f} · "
                                  f"{'in' if pilot else 'outside'} pilot scope"
                                  + (f" · rules: {', '.join(rules.hits)}" if rules.hits else ""),
                       "data": {"reasons": reasons, "confidence": detail}}],
        }
    return router
