"""Node 0 (Input Guard) and Node 1 (Triage Agent)."""
from __future__ import annotations

from typing import Any, Callable

from resolveiq.agents.prompts import TRIAGE_SYSTEM, ticket_block
from resolveiq.agents.state import AgentState, llm_meta
from resolveiq.guardrails.input_guard import inspect_input
from resolveiq.llm import mock
from resolveiq.llm.provider import LLMUnavailable
from resolveiq.observability import tracing
from resolveiq.schemas import TriageResult
from resolveiq.services import Services


def make_input_guard(svc: Services) -> Callable[[AgentState], dict[str, Any]]:
    def input_guard(state: AgentState) -> dict[str, Any]:
        raw = state["raw_ticket"]
        with svc.audit.node(state["run_id"], "input_guard", raw.get("ticket_id")) as log:
            ticket, results, withheld = inspect_input(raw)
            injection = any(r.name == "prompt_injection_scan" and not r.passed for r in results)
            usable = ticket is not None and bool(ticket.text)
            log.update({"usable": usable, "withheld": list(withheld), "injection": injection})
            text = f"{raw.get('subject') or ''}\n{raw.get('description') or ''}".strip()
            checked = {"label_leakage_strip": {"fields_checked": ["resolution_notes", "status"]},
                       "schema_validation": {"fields_present": sorted(k for k, v in raw.items() if v not in (None, "", []))},
                       "prompt_injection_scan": {"text": text},
                       "pii_masking": {"masked_in": ["audit log", "Langfuse traces"]}}
            for r in results:
                svc.audit.event(state["run_id"], "input_guard", "guardrail", ticket_id=raw.get("ticket_id"),
                                status="ok" if r.passed else "fail", payload=r.model_dump())
                tracing.record_guardrail(r.model_dump(), checked.get(r.name))
        return {
            "ticket": ticket.model_dump() if ticket else {"ticket_id": str(raw.get("ticket_id") or "INVALID"),
                                                          "subject": "", "description": ""},
            "withheld": withheld,
            "injection_detected": injection,
            "guardrails": [r.model_dump() | {"stage": "input"} for r in results],
            "trace": [{"node": "Input Guard", "summary": "ticket validated; answer fields withheld; injection scan "
                       + ("FLAGGED" if injection else "clean"), "data": {"withheld": list(withheld)}}],
            **({} if usable else {"route": "needs_clarification", "proposed_route": "needs_clarification",
                                  "clarification": {"questions": ["Please describe the problem: which device, what you see, and since when?"],
                                                    "reason": "Empty or invalid ticket."},
                                  "status": "Awaiting Info"}),
        }
    return input_guard


def make_triage(svc: Services) -> Callable[[AgentState], dict[str, Any]]:
    def triage(state: AgentState) -> dict[str, Any]:
        ticket = state["ticket"]
        user = f"Classify this incident.\n{ticket_block(ticket)}"
        calls, errors = [], []
        with svc.audit.node(state["run_id"], "triage", ticket["ticket_id"]) as log:
            try:
                res = svc.llm.structured(task="triage", tier="fast", schema=TriageResult, system=TRIAGE_SYSTEM,
                                         user=user, context={"ticket": ticket}, run_id=state["run_id"],
                                         ticket_id=ticket["ticket_id"])
                result: TriageResult = res.value
                calls.append(llm_meta(res, "triage"))
                source = res.provider
            except LLMUnavailable as exc:
                # Degraded mode: deterministic keyword classifier keeps the pipeline (and safety rules) running.
                result = TriageResult.model_validate(mock.triage({"ticket": ticket}))
                result.confidence = min(result.confidence, 0.5)
                errors.append(str(exc))
                source = "heuristic_fallback"
            log.update({"category": result.category, "is_it": result.is_it_issue, "vague": result.is_vague,
                        "source": source})
        return {
            "triage": result.model_dump() | {"source": source},
            "llm_calls": calls, "errors": errors,
            "trace": [{"node": "Triage Agent", "summary": f"{result.category} / {result.subcategory} · "
                       f"IT issue: {result.is_it_issue} · vague: {result.is_vague} · sentiment: {result.sentiment}"
                       + (" · category corrected" if result.category_corrected else ""),
                       "data": result.model_dump()}],
        }
    return triage
