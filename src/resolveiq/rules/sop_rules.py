"""ServeWell L1->L2 Escalation SOP encoded as deterministic rules.

Policy belongs in code, not in LLM judgment: priority overrides, SLA deadlines, the
do-not-escalate list, hard escalation triggers and mandatory escalation fields are all
computed here, unit-tested, and cited by name in the audit trail ("rule_hits").
Source: kb/sop/escalation-procedure.md
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from resolveiq.schemas import Enrichment, Ticket, TriageResult

PRIORITIES = ["P1", "P2", "P3", "P4"]
REQUESTER_STEPS_EXHAUSTED = 3  # distinct troubleshooting actions already tried by the requester
PERSISTS = ["still", "persists", "persisting", "didn't work", "did not work", "doesn't work", "not working",
            "no luck", "same issue", "same problem", "keeps", "again", "remains", "unsuccessful"]
PEAK_WINDOWS = [(11, 14), (18, 21)]  # SOP: 11:00-14:00 and 18:00-21:00 local store time

HARDWARE_FAILURE = ["smoke", "burning smell", "sparks", "physically damaged", "physical damage", "cracked",
                    "water damage", "liquid spill", "won't power on", "will not power on", "does not power on",
                    "no power at all", "completely dead", "is dead", "hardware failure", "needs replacement",
                    "blank display and non-functional buttons"]
SELF_SERVICE = ["how do i", "how to ", "password reset", "reset my password", "forgot password", "forgot my password",
                "generate a report", "sales report", "daily report", "add a new user", "new user account",
                "training", "feature request", "suggestion"]
BILLING = ["invoice", "billing dispute", "subscription", "license key", "licence key", "service plan"]
P1_IMPACT = ["all terminals", "all pos", "entire store", "store is down", "complete outage", "cannot take any payment",
             "can't take any payment", "no payments", "multiple locations", "all stores"]
P2_IMPACT = ["multiple terminals", "half of", "50%", "back office", "back-office", "several devices"]


def _shift(priority: str, levels: int) -> str:
    """levels > 0 raises urgency (P3 -> P2)."""
    idx = PRIORITIES.index(priority) - levels
    return PRIORITIES[max(0, min(len(PRIORITIES) - 1, idx))]


def has_any(text: str, phrases: list[str]) -> list[str]:
    low = text.lower()
    return [p.strip() for p in phrases if p in low]


def base_priority(ticket: Ticket) -> tuple[str, str]:
    if ticket.priority in PRIORITIES:
        return ticket.priority, "priority from ticket"
    if has_any(ticket.text, P1_IMPACT):
        return "P1", "impact wording indicates complete outage / payments unavailable"
    if has_any(ticket.text, P2_IMPACT):
        return "P2", "impact wording indicates partial outage"
    return "P3", "default for a single-device issue"


def is_peak(dt: datetime | None) -> bool:
    return bool(dt) and any(start <= dt.hour < end for start, end in PEAK_WINDOWS)


def compute_priority(ticket: Ticket, *, store_type: str | None, recurring_count: int, customer_escalation: bool,
                     known_workaround: bool, max_shift: int = 1) -> tuple[str, str, list[str]]:
    """Returns (original, final, reasons). Net override change is capped at +/-max_shift."""
    base, why = base_priority(ticket)
    reasons = [f"Base {base}: {why}"]
    delta = 0
    if is_peak(ticket.opened_at()):
        delta += 1
        reasons.append("+1 peak service hours (11-14 / 18-21)")
    if recurring_count > 2:
        delta += 1
        reasons.append(f"+1 recurring: {recurring_count} same-category tickets at this store in 30 days")
    if (store_type or "").lower() == "corporate":
        delta += 1
        reasons.append("+1 corporate (VIP) location")
    if known_workaround:
        delta -= 1
        reasons.append("-1 known issue with documented workaround/patch")
    capped = max(-max_shift, min(max_shift, delta))
    if capped != delta:
        reasons.append(f"net change {delta:+d} capped at {capped:+d} (priority.max_shift)")
    final = _shift(base, capped)
    if customer_escalation and PRIORITIES.index(final) > 1:
        final = "P2"
        reasons.append("customer escalation: raised to P2 and flagged for manager (SOP override)")
    return base, final, reasons


def sla_deadlines(sla: dict[str, Any], opened: datetime | None) -> dict[str, Any]:
    if not sla:
        return {}
    out = {k: sla[k] for k in ("first_response_minutes", "resolution_target_minutes", "escalation_to_l2_minutes")
           if k in sla}
    if opened:
        out["first_response_due"] = (opened + timedelta(minutes=sla["first_response_minutes"])).isoformat()
        out["resolution_due"] = (opened + timedelta(minutes=sla["resolution_target_minutes"])).isoformat()
        out["escalate_to_l2_by"] = (opened + timedelta(minutes=sla["escalation_to_l2_minutes"])).isoformat()
    return out


@dataclass
class RuleOutcome:
    forced_route: str | None = None
    hits: list[str] = field(default_factory=list)       # machine-readable rule ids
    reasons: list[str] = field(default_factory=list)    # human-readable explanations


def evaluate_routing_rules(ticket: Ticket, triage: TriageResult, enr: Enrichment,
                           memory: dict[str, Any] | None = None) -> RuleOutcome:
    """Hard SOP rules, checked in order. The first forcing rule wins; later ones are still recorded."""
    out = RuleOutcome()
    text = ticket.text

    def force(route: str, rule_id: str, reason: str) -> None:
        out.hits.append(rule_id)
        out.reasons.append(reason)
        if out.forced_route is None:
            out.forced_route = route

    if not triage.is_it_issue:
        force("non_it", "NON_IT_REQUEST", "Not an IT incident (HR/payroll/personal request) — redirect, do not troubleshoot.")
    billing = has_any(text, BILLING)
    if billing:
        force("non_it", "SOP_BILLING", f"Billing/licensing ({', '.join(billing)}) goes to Billing@servewell.in, not L2 (SOP do-not-escalate #3).")
    if triage.is_vague:
        force("needs_clarification", "VAGUE_TICKET", "Device and symptom are too unclear to act on — ask targeted questions first.")
    if ticket.system_version and not enr.system_known:
        force("l2_escalation", "UNKNOWN_SYSTEM",
              f"'{ticket.system_version}' is not in the version matrix or KB — no grounded guidance possible, no guessing.")
    if triage.customer_requests_escalation:
        force("l2_escalation", "SOP_CUSTOMER_ESCALATION", "Requester asked for escalation / complaint (SOP priority override).")
    if enr.l1_history_entries >= 2:
        force("l2_escalation", "SOP_STEPS_EXHAUSTED",
              f"L1 has already worked this ticket ({enr.l1_history_entries} history entries) and it is still open.")
    if len(triage.steps_already_tried) >= REQUESTER_STEPS_EXHAUSTED and has_any(text, PERSISTS):
        force("l2_escalation", "SOP_REQUESTER_STEPS_EXHAUSTED",
              f"Requester already performed {len(triage.steps_already_tried)} troubleshooting steps and says the issue "
              "persists (SOP Step 2: escalate when basic troubleshooting does not resolve it).")
    if triage.mentions_prior_fix:
        extra = f" ({enr.recurring_count_30d} same-category tickets at this store in 30 days)" if enr.recurring_count_30d else ""
        force("l2_escalation", "RECURRING_AFTER_FIX",
              f"Issue recurred after a previous fix — the earlier resolution did not hold{extra} (SOP recurring-issue override).")
    repeat = (memory or {}).get("repeat_issue")
    if repeat:
        force("l2_escalation", "REPEAT_ISSUE_AFTER_GUIDED_FIX",
              f"Same {triage.category} issue at this store {repeat['age_days']} days after guided fix "
              f"{repeat['ticket_id']} ({len(repeat.get('steps_given') or [])} steps given; "
              f"{repeat.get('evidence', 'same issue')}) — the L1 fix did not hold.")
    hw = has_any(text, HARDWARE_FAILURE)
    if hw:
        force("l2_escalation", "HARDWARE_FAILURE", f"Physical/hardware failure indicators: {', '.join(hw)}.")
    if enr.priority_original == "P1":
        # only impact-level P1 (reported P1 or outage wording); a P2 raised to P1 by peak-hours/VIP overrides is
        # urgent but may still be a quick L1 fix, so the router decides (the P1 SLA and on-call paging still apply)
        force("l2_escalation", "P1_INCIDENT", "P1 incident: L2 ownership plus on-call notification (SOP Step 6).")
    selfserve = has_any(text, SELF_SERVICE)
    if selfserve and not out.forced_route:
        force("l1_self_service", "SOP_DO_NOT_ESCALATE",
              f"How-to / account request ({', '.join(selfserve)}) — resolve with KB article (SOP do-not-escalate #1).")
    return out


def missing_escalation_fields(asset_found: bool, error_codes: list[str], steps_tried: list[str],
                              store_impact: str) -> list[str]:
    """SOP Step 3 mandatory fields."""
    missing = []
    if not asset_found:
        missing.append("asset_id (valid CMDB asset)")
    if not error_codes:
        missing.append("error_code")
    if not steps_tried:
        missing.append("steps_already_tried")
    if not store_impact.strip():
        missing.append("store_impact")
    return missing
