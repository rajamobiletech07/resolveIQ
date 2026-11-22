"""Node 7 (HITL Gate) and Node 8 (Action & Communication)."""
from __future__ import annotations

from typing import Any, Callable

from langgraph.types import interrupt

from resolveiq.agents.state import AgentState
from resolveiq.observability.tracing import traced_call
from resolveiq.schemas import HITLDecision
from resolveiq.services import Services

STATUS = {
    "l1_guided": ("In Progress - Guided", "L1 Agent Assist"),
    "l1_self_service": ("Awaiting Confirmation - Self-service", "L1 Agent Assist"),
    "l2_escalation": ("Escalated", "L2 Support Team"),
    "needs_clarification": ("Awaiting Info", "L1 Agent Assist"),
    "non_it": ("Redirected", "Non-IT"),
}


def hitl_reasons(svc: Services, state: AgentState) -> list[str]:
    cfg, route = svc.settings.hitl, state["route"]
    reasons = []
    g = state.get("guidance") or {}
    if route in ("l1_guided", "l1_self_service"):
        if cfg.approve_automations and g.get("automation_id"):
            reasons.append(f"automation:{g['automation_id']}")
        if cfg.review_low_confidence and state.get("confidence", 1) < svc.settings.guardrails.confidence_threshold:
            reasons.append(f"low_confidence:{state.get('confidence', 0):.2f}")
        # outside the pilot, guided fixes need review; a KB how-to answer (self-service) is low risk
        if cfg.review_outside_pilot and route == "l1_guided" and not state["routing"].get("in_pilot_scope"):
            reasons.append("outside_pilot_scope")
        if state.get("injection_detected"):
            reasons.append("prompt_injection_flag")
    if route == "l2_escalation" and cfg.approve_p1 and (state.get("escalation") or {}).get("priority") == "P1":
        reasons.append("p1_oncall_page")
    return reasons


def make_hitl_gate(svc: Services) -> Callable[[AgentState], dict[str, Any]]:
    def hitl_gate(state: AgentState) -> dict[str, Any]:
        ticket = state["ticket"]
        if (state.get("hitl") or {}).get("decision"):   # one human review per run
            return {}
        reasons = hitl_reasons(svc, state)
        if not reasons:
            return {"hitl": {"required": False, "reasons": []},
                    "trace": [{"node": "HITL Gate", "summary": "no human approval needed (autonomous within policy)"}]}
        proposal = {"route": state["route"], "priority": (state.get("escalation") or state["enrichment"]).get(
                        "priority") or state["enrichment"].get("priority_final"),
                    "confidence": state.get("confidence"),
                    "automation": (state.get("guidance") or {}).get("automation_id"),
                    "steps": [s["instruction"] for s in (state.get("guidance") or {}).get("steps", [])][:8],
                    "escalation_summary": (state.get("escalation") or {}).get("executive_summary")}
        mode = state.get("hitl_mode", "interactive")
        if mode == "interactive":
            svc.itsm.request_approval(state["run_id"], state["run_id"], ticket["ticket_id"], reasons, proposal)
            svc.audit.event(state["run_id"], "hitl_gate", "hitl", ticket_id=ticket["ticket_id"], status="pending",
                            payload={"reasons": reasons})
            raw = interrupt({"thread_id": state["run_id"], "ticket_id": ticket["ticket_id"],
                             "reasons": reasons, "proposal": proposal})
            decision = HITLDecision.model_validate(raw)
        else:
            decision = HITLDecision(approved=(mode == "auto_approve"), reviewer=f"policy:{mode}",
                                    note="non-interactive run")
        svc.itsm.decide_approval(state["run_id"], decision.approved, decision.reviewer, decision.note)
        svc.audit.event(state["run_id"], "hitl_gate", "hitl", ticket_id=ticket["ticket_id"],
                        status="approved" if decision.approved else "rejected", payload=decision.model_dump())
        out: dict[str, Any] = {"hitl": {"required": True, "reasons": reasons, "decision": decision.model_dump()},
                               "trace": [{"node": "HITL Gate",
                                          "summary": f"{'APPROVED' if decision.approved else 'REJECTED'} by "
                                                     f"{decision.reviewer} · reasons: {', '.join(reasons)}"
                                                     + (f" · note: {decision.note}" if decision.note else "")}]}
        if not decision.approved:
            review_reasons = [r for r in reasons if not r.startswith(("automation:", "p1_oncall_page"))]
            if state["route"] != "l2_escalation" and review_reasons:
                out["route"] = "l2_escalation"     # reviewer did not trust the L1 answer -> escalate
            if state.get("guidance"):
                out["guidance"] = {**state["guidance"], "automation_id": None}
        return out
    return hitl_gate


def after_hitl(state: AgentState) -> str:
    return "escalate" if state["route"] == "l2_escalation" and not state.get("escalation") else "act"


def _message(state: AgentState, actions: list[dict[str, Any]]) -> str:
    t, tri, route = state["ticket"], state.get("triage", {}), state["route"]
    who = (t.get("submitted_by") or "").strip()
    name = "there" if not who else (who if who.lower().startswith(("store", "team")) else who.split()[0])
    lines = [f"Hi {name},"]
    if tri.get("sentiment") in ("frustrated", "angry"):
        lines.append("I'm sorry this has been disrupting your service — I've prioritised it.")
    if route in ("l1_guided", "l1_self_service") and state.get("guidance"):
        g = state["guidance"]
        if g.get("diagnosis"):
            lines.append(f"**Likely cause:** {g['diagnosis']}")
        for a in actions:
            if a["type"] == "automation":
                lines.append(f"I ran a remote action for you: **{a['name']}** → {a['result']}")
        lines.append("Please try these steps:")
        lines += [f"{s['step']}. {s['instruction']}" for s in g.get("steps", [])]
        if g.get("verification"):
            lines.append(f"**To confirm it's fixed:** {g['verification']}")
        lines.append("If it is still not working, reply **'not fixed'** and I'll escalate to our specialist team "
                     "with everything you've tried.")
    elif route == "l2_escalation":
        esc = state.get("escalation") or {}
        sla = esc.get("sla", {})
        mins = sla.get("first_response_minutes")
        lines.append("Your issue has been escalated to our specialist (L2) team"
                     + (f". You can expect an update within {mins} minutes" if mins else "") + ".")
        if esc.get("missing_fields"):
            lines.append("To speed things up, please reply with: " + ", ".join(
                f.split(" (")[0].replace("_", " ") for f in esc["missing_fields"]) + ".")
    elif route == "needs_clarification":
        c = state.get("clarification") or {}
        lines.append("I need a few details before I can help:")
        lines += [f"- {q}" for q in c.get("questions", [])]
    elif route == "non_it":
        r = state.get("redirect") or {}
        lines.append(f"This request isn't something IT support can resolve. Please contact the {r.get('target')} "
                     f"({r.get('contact')}). I've closed this IT ticket so it doesn't wait in our queue.")
    lines.append(f"Ticket: {t['ticket_id']}")
    return "\n\n".join(lines)


def _work_note(state: AgentState, actions: list[dict[str, Any]]) -> str:
    r, enr = state.get("routing", {}), state.get("enrichment", {})
    failed = [g["name"] for g in state.get("guardrails", []) if not g.get("passed")]
    cited = [s["citation"] for s in (state.get("guidance") or {}).get("steps", [])]
    providers = sorted({c["provider"] for c in state.get("llm_calls", [])})
    return "\n".join([
        f"[ResolveIQ] route={state['route']} (proposed {state.get('proposed_route')}, by {r.get('decided_by')}), "
        f"confidence={state.get('confidence', 0):.2f}",
        f"priority {enr.get('priority_original')}→{enr.get('priority_final')}: {'; '.join(enr.get('priority_reasons', []))}",
        f"rules: {', '.join(r.get('rule_hits', [])) or 'none'} | reasons: {' '.join(r.get('reasons', []))}",
        f"KB cited: {', '.join(dict.fromkeys(cited)) or 'n/a'}",
        f"guardrails failed: {', '.join(failed) or 'none'} | flags: {', '.join(enr.get('flags', [])) or 'none'}",
        f"HITL: {state.get('hitl', {}).get('decision') or 'not required'}",
        f"actions: {[a['name'] for a in actions] or 'none'} | LLM providers: {', '.join(providers) or 'none'}",
    ])


def make_act(svc: Services) -> Callable[[AgentState], dict[str, Any]]:
    def act(state: AgentState) -> dict[str, Any]:
        ticket, route = state["ticket"], state["route"]
        tri, enr = state.get("triage", {}), state.get("enrichment", {})
        actions: list[dict[str, Any]] = []
        with svc.audit.node(state["run_id"], "act", ticket["ticket_id"]) as log:
            decision = (state.get("hitl") or {}).get("decision")
            auto_id = (state.get("guidance") or {}).get("automation_id")
            if route in ("l1_guided", "l1_self_service") and auto_id and decision and decision["approved"]:
                item = svc.catalog.get(auto_id)
                res = traced_call("run-automation", "tool", {"automation_id": auto_id, "approved_by": decision["reviewer"]},
                                  lambda: svc.itsm.run_automation(ticket["ticket_id"], item, decision["reviewer"]))
                actions.append({"type": "automation", "name": item["name"], **res})
            status, queue = STATUS[route]
            prio = (state.get("escalation") or {}).get("priority") or enr.get("priority_final") or ticket.get("priority") or "P3"
            traced_call("update-itsm-ticket", "tool", {"ticket_id": ticket["ticket_id"], "status": status,
                                                        "queue": queue, "priority": prio, "route": route},
                        lambda: svc.itsm.upsert_ticket(ticket, route=route, status=status, queue=queue, priority=prio,
                                   category=tri.get("category") or ticket.get("category") or "Unknown",
                                   subcategory=tri.get("subcategory") or ticket.get("subcategory") or "",
                                   confidence=state.get("confidence", 0.0), run_id=state["run_id"]),
                        lambda _: {"updated": True})
            actions.append({"type": "itsm_update", "name": f"status → {status}, queue → {queue}, {prio}"})
            note = _work_note(state, actions)
            message = _message(state, actions)
            traced_call("post-ticket-comments", "tool", {"internal_work_note": note, "requester_reply": message},
                        lambda: (svc.itsm.add_comment(ticket["ticket_id"], note, visibility="internal"),
                                 svc.itsm.add_comment(ticket["ticket_id"], message, visibility="public")),
                        lambda _: {"posted": 2})
            actions.append({"type": "comment", "name": "work note + requester reply posted"})
            store_label = ((enr.get("store") or {}).get("store_name") or ticket.get("store_name")
                           or ticket.get("store_id") or "unknown store")
            if route == "l2_escalation":
                esc = state.get("escalation") or {}
                p1_declined = (decision and not decision["approved"] and "p1_oncall_page" in
                               (state.get("hitl") or {}).get("reasons", []))
                for rcpt in esc.get("notify", []):
                    if rcpt == "oncall@servewell.in" and p1_declined:
                        continue
                    subject = f"[ESCALATION] Ticket #{ticket['ticket_id']} - {store_label} - {prio}"
                    traced_call("send-notification", "tool", {"recipient": rcpt, "subject": subject},
                                lambda: svc.itsm.notify(ticket["ticket_id"], rcpt, subject, esc.get("executive_summary", "")),
                                lambda _: {"sent": True})
                    actions.append({"type": "notify", "name": f"notified {rcpt}"})
            if route == "non_it" and (state.get("redirect") or {}).get("contact", "").endswith("@servewell.in"):
                svc.itsm.notify(ticket["ticket_id"], state["redirect"]["contact"], f"Redirected request {ticket['ticket_id']}",
                                ticket.get("description", ""))
                actions.append({"type": "notify", "name": f"forwarded to {state['redirect']['contact']}"})
            log.update({"status": status, "actions": [a["name"] for a in actions]})
        return {"actions": actions, "requester_message": message, "work_note": note, "status": status,
                "trace": [{"node": "Action & Comms", "summary": " · ".join(a["name"] for a in actions)}]}
    return act
