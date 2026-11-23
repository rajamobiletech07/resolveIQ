"""Nodes 5a-5d (Resolution, Escalation, Clarification, Redirect) and Node 6 (Output Guard)."""
from __future__ import annotations

from typing import Any, Callable

from resolveiq.agents.prompts import (CLARIFY_SYSTEM, ESCALATE_SYSTEM, RESOLVE_SYSTEM, dumps, excerpts_block,
                                      ticket_block)
from resolveiq.agents.memory_nodes import memory_block
from resolveiq.agents.state import AgentState, llm_meta
from resolveiq.guardrails.confidence import combine
from resolveiq.guardrails.grounding import check_grounding
from resolveiq.guardrails.policy import check_automation, check_forbidden_actions
from resolveiq.llm import mock
from resolveiq.llm.provider import LLMUnavailable
from resolveiq.observability import tracing
from resolveiq.rules.sop_rules import BILLING, has_any, missing_escalation_fields
from resolveiq.schemas import ClarificationRequest, EscalationPackage, EscalationSummary, GuardrailResult, Guidance
from resolveiq.services import Services


def _enr_context(enr: dict[str, Any]) -> dict[str, Any]:
    return {k: enr.get(k) for k in ("asset", "asset_found", "known_bug", "warranty_active", "priority_final",
                                     "sla", "similar_tickets", "related_tickets", "flags", "system_version_used")}


# ----------------------------------------------------------------------------- 5a resolution
def make_resolve(svc: Services) -> Callable[[AgentState], dict[str, Any]]:
    def resolve(state: AgentState) -> dict[str, Any]:
        ticket, tri, enr = state["ticket"], state["triage"], state["enrichment"]
        chunks = state.get("retrieved", [])
        if state["route"] == "l1_self_service":
            chunks = sorted(chunks, key=lambda c: c["doc_type"] != "faq")
        # how-to answers never carry remote actions; only guided fixes may propose a pre-approved automation
        automations = [] if state["route"] == "l1_self_service" else svc.catalog.for_category(tri.get("category"))
        user = (f"{ticket_block(ticket)}\n<triage>\n{dumps(tri)}\n</triage>\n"
                f"<asset_and_history>\n{dumps(_enr_context(enr))}\n</asset_and_history>\n"
                f"{memory_block(state.get('memory'))}\n"
                f"<automation_catalog>\n{dumps([{k: a[k] for k in ('id', 'name', 'description')} for a in automations])}"
                f"\n</automation_catalog>\n<knowledge_base>\n{excerpts_block(chunks)}\n</knowledge_base>")
        with svc.audit.node(state["run_id"], "resolve", ticket["ticket_id"]) as log:
            try:
                res = svc.llm.structured(task="resolve", tier="reasoning", schema=Guidance, system=RESOLVE_SYSTEM,
                                         user=user, context={"chunks": chunks, "automations": automations,
                                                             "ticket": ticket, "triage": tri},
                                         run_id=state["run_id"], ticket_id=ticket["ticket_id"])
            except LLMUnavailable as exc:
                log.update({"_status": "fail"})
                return {"guidance": None, "errors": [str(exc)],
                        "trace": [{"node": "Resolution Agent", "summary": "LLM unavailable — no guidance produced"}]}
            g: Guidance = res.value
            log.update({"steps": len(g.steps), "automation": g.automation_id})
        return {"guidance": g.model_dump(), "llm_calls": [llm_meta(res, "resolve")],
                "trace": [{"node": "Resolution Agent",
                           "summary": f"{len(g.steps)} draft steps · automation proposed: {g.automation_id or 'none'}",
                           "data": g.model_dump()}]}
    return resolve


# ----------------------------------------------------------------------------- 6 output guard
def make_output_guard(svc: Services) -> Callable[[AgentState], dict[str, Any]]:
    gcfg = svc.settings.guardrails

    def output_guard(state: AgentState) -> dict[str, Any]:
        ticket, tri = state["ticket"], state["triage"]
        g_raw = state.get("guidance")
        results: list[GuardrailResult] = []
        with svc.audit.node(state["run_id"], "output_guard", ticket["ticket_id"]) as log:
            if not g_raw:
                results.append(GuardrailResult(name="guidance_available", passed=False,
                                               detail="no schema-valid guidance from any provider",
                                               action="downgraded to L2 escalation"))
                out = {"route": "l2_escalation", "guidance": None}
            else:
                g = Guidance.model_validate(g_raw)
                kept, dropped, grounding = check_grounding(g, [*map(_chunk, state.get("retrieved", []))],
                                                           gcfg.grounding_min_overlap)
                results.append(grounding)
                kept, forbidden = check_forbidden_actions(kept, gcfg.forbidden_action_terms)
                results.append(forbidden)
                proposed_auto = None if state["route"] == "l1_self_service" else g.automation_id
                automation, auto_res = check_automation(proposed_auto, svc.catalog, tri.get("category"))
                results.append(auto_res)
                flags = list(state["enrichment"].get("flags", []))
                if dropped or not forbidden.passed:
                    flags.append("steps_dropped_by_guardrail")
                router_conf = state["routing"].get("confidence", 0.5)
                top = state["retrieved"][0]["dense_score"] if state.get("retrieved") else 0.0
                conf, detail = combine(tri.get("confidence", 0.5),
                                       0.9 if state["routing"]["decided_by"] == "rule" else _llm_conf(state),
                                       top, flags)
                enough = len(kept) >= gcfg.min_grounded_steps
                results.append(GuardrailResult(
                    name="minimum_grounded_steps", passed=enough,
                    detail=f"{len(kept)} grounded steps (minimum {gcfg.min_grounded_steps})",
                    action="" if enough else "downgraded to L2 escalation (not enough grounded guidance)"))
                results.append(GuardrailResult(
                    name="confidence_gate", passed=conf >= gcfg.confidence_threshold,
                    detail=f"confidence {conf:.2f} vs threshold {gcfg.confidence_threshold}",
                    action="" if conf >= gcfg.confidence_threshold else "human review required before sending"))
                new_g = g.model_copy(update={"steps": kept, "automation_id": automation}).model_dump()
                out = {"guidance": new_g, "confidence": conf, "confidence_detail": detail}
                if not enough:
                    out["route"] = "l2_escalation"
                log.update({"kept": len(kept), "dropped": len(dropped), "confidence": conf, "router_conf": router_conf})
            draft = (g_raw or {}).get("steps", [])
            checked = {  # what each check looked at, recorded as the guardrail observation's input
                "grounding_check": [{"instruction": s["instruction"], "citation": s["citation"]} for s in draft],
                "forbidden_action_policy": [s["instruction"] for s in draft],
                "automation_allowlist": {"automation_id": (g_raw or {}).get("automation_id"),
                                         "category": tri.get("category"), "route": state["route"]},
                "minimum_grounded_steps": {"minimum": gcfg.min_grounded_steps},
                "confidence_gate": {"threshold": gcfg.confidence_threshold, **out.get("confidence_detail", {})},
                "guidance_available": {"route": state["route"]},
            }
            for r in results:
                svc.audit.event(state["run_id"], r.name, "guardrail", ticket_id=ticket["ticket_id"],
                                status="ok" if r.passed else "fail", payload=r.model_dump())
                tracing.record_guardrail(r.model_dump(), checked.get(r.name))
        failed = [r.name for r in results if not r.passed]
        downgraded = out.get("route") == "l2_escalation"
        return out | {
            "guardrails": [r.model_dump() | {"stage": "output"} for r in results],
            "trace": [{"node": "Output Guard",
                       "summary": ("DOWNGRADED to L2 · " if downgraded else "") +
                                  (f"failed: {', '.join(failed)}" if failed else "all output checks passed"),
                       "data": [r.model_dump() for r in results]}],
        }
    return output_guard


def _chunk(c: dict[str, Any]) -> Any:
    from resolveiq.schemas import RetrievedChunk
    return RetrievedChunk.model_validate(c)


def _llm_conf(state: AgentState) -> float:
    detail = state.get("confidence_detail", {}).get("components", {})
    return detail.get("router", 0.6)


# ----------------------------------------------------------------------------- 5b escalation
def make_escalate(svc: Services) -> Callable[[AgentState], dict[str, Any]]:
    def escalate(state: AgentState) -> dict[str, Any]:
        ticket, tri, enr, routing = state["ticket"], state["triage"], state["enrichment"], state["routing"]
        reasons = list(routing.get("reasons", []))
        if state.get("guidance") is None and routing["route"] != "l2_escalation":
            reasons.append("Guardrail downgrade: no sufficiently grounded L1 guidance.")
        if state.get("hitl", {}).get("decision") and not state["hitl"]["decision"]["approved"]:
            reasons.append(f"Human reviewer rejected the L1 answer: {state['hitl']['decision'].get('note') or 'no note'}")
        user = (f"{ticket_block(ticket)}\n<triage>\n{dumps(tri)}\n</triage>\n<facts>\n{dumps(_enr_context(enr))}\n"
                f"</facts>\n<escalation_reasons>\n{dumps(reasons)}\n</escalation_reasons>\n"
                f"{memory_block(state.get('memory'))}")
        calls, errors = [], []
        with svc.audit.node(state["run_id"], "escalate", ticket["ticket_id"]) as log:
            try:
                res = svc.llm.structured(task="escalate", tier="reasoning", schema=EscalationSummary,
                                         system=ESCALATE_SYSTEM, user=user,
                                         context={"ticket": ticket, "triage": tri, "enrichment": enr, "reasons": reasons},
                                         run_id=state["run_id"], ticket_id=ticket["ticket_id"])
                summ: EscalationSummary = res.value
                calls.append(llm_meta(res, "escalate"))
            except LLMUnavailable as exc:
                summ = EscalationSummary.model_validate(
                    mock.escalate({"ticket": ticket, "triage": tri, "enrichment": enr, "reasons": reasons}))
                errors.append(str(exc))
            asset = enr.get("asset") or {}
            steps = list(tri.get("steps_already_tried", [])) + [h.get("note", "") for h in ticket.get("ticket_history", [])]
            repeat = (state.get("memory") or {}).get("repeat_issue")
            if repeat:  # the earlier guided fix is part of what was already tried
                steps += [f"(given in {repeat['ticket_id']}, {repeat['date'][:10]}) {s}" for s in repeat.get("steps_given") or []]
            prio = enr.get("priority_final", "P3")
            notify = ["it-l2@servewell.in"]
            if prio == "P1":
                notify.append("oncall@servewell.in")
            if tri.get("customer_requests_escalation"):
                notify.append("it-manager@servewell.in")
            store = enr.get("store") or {}
            pkg = EscalationPackage(
                executive_summary=summ.executive_summary, suspected_cause=summ.suspected_cause,
                asset_id=enr.get("asset_id_used"), asset_type=asset.get("asset_type"),
                error_codes=tri.get("error_codes", []), steps_tried=[s for s in steps if s],
                store_impact=summ.store_impact, recommended_l2_actions=summ.recommended_l2_actions,
                priority=prio, priority_justification=enr.get("priority_reasons", []),
                contact={"requester": ticket.get("submitted_by"), "phone": ticket.get("contact_phone"),
                         "store": store.get("store_name") or ticket.get("store_name"),
                         "store_phone": store.get("support_phone"), "region_manager": store.get("region_manager")},
                sla=enr.get("sla", {}), notify=notify,
                missing_fields=missing_escalation_fields(bool(enr.get("asset_found")), tri.get("error_codes", []),
                                                         [s for s in steps if s], summ.store_impact),
                kb_consulted=list(dict.fromkeys(c["doc_path"] for c in state.get("retrieved", []))),
            )
            log.update({"priority": prio, "missing": pkg.missing_fields, "notify": notify})
        return {"route": "l2_escalation", "escalation": pkg.model_dump(), "llm_calls": calls, "errors": errors,
                "trace": [{"node": "Escalation Agent",
                           "summary": f"SOP package for L2 · {prio} · notify {', '.join(notify)}"
                                      + (f" · missing: {', '.join(pkg.missing_fields)}" if pkg.missing_fields else
                                         " · all mandatory fields present"),
                           "data": pkg.model_dump()}]}
    return escalate


# ----------------------------------------------------------------------------- 5c clarification
def make_clarify(svc: Services) -> Callable[[AgentState], dict[str, Any]]:
    def clarify(state: AgentState) -> dict[str, Any]:
        ticket, tri, enr = state["ticket"], state["triage"], state["enrichment"]
        missing = []
        if tri.get("category") == "Unknown" or tri.get("is_vague"):
            missing.append("device")
        if not enr.get("asset_found"):
            missing.append("asset_id")
        calls, errors = [], []
        with svc.audit.node(state["run_id"], "clarify", ticket["ticket_id"]):
            try:
                res = svc.llm.structured(task="clarify", tier="fast", schema=ClarificationRequest, system=CLARIFY_SYSTEM,
                                         user=f"{ticket_block(ticket)}\nMissing information: {missing}",
                                         context={"missing": missing}, run_id=state["run_id"],
                                         ticket_id=ticket["ticket_id"])
                req: ClarificationRequest = res.value
                calls.append(llm_meta(res, "clarify"))
            except LLMUnavailable as exc:
                req = ClarificationRequest.model_validate(mock.clarify({"missing": missing}))
                errors.append(str(exc))
        return {"clarification": req.model_dump(), "llm_calls": calls, "errors": errors,
                "trace": [{"node": "Clarification", "summary": f"{len(req.questions)} questions for the requester",
                           "data": req.model_dump()}]}
    return clarify


# ----------------------------------------------------------------------------- 5d redirect (non-IT)
def make_redirect(svc: Services) -> Callable[[AgentState], dict[str, Any]]:
    def redirect(state: AgentState) -> dict[str, Any]:
        ticket = state["ticket"]
        text = f"{ticket.get('subject', '')} {ticket.get('description', '')}"
        if has_any(text, BILLING):
            target, contact = "Billing team", "Billing@servewell.in"
        elif any(w in text.lower() for w in ("salary", "payroll", "payslip", "pay slip", "leave", "hr ", "shift schedule")):
            target, contact = "HR / Payroll team", "your HR business partner or the HR portal"
        else:
            target, contact = "the relevant business team", "your store/region manager"
        with svc.audit.node(state["run_id"], "redirect", ticket["ticket_id"]):
            pass
        return {"redirect": {"target": target, "contact": contact},
                "trace": [{"node": "Redirect (non-IT)", "summary": f"redirected to {target}"}]}
    return redirect
