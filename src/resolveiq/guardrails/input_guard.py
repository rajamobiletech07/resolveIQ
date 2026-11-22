"""Input guardrails: schema validation, label-leakage strip, prompt-injection scan.

Ticket text is untrusted user input. It is passed to the LLM only inside <ticket> tags as
data, and suspicious instructions are flagged (and lower confidence) rather than obeyed.
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from resolveiq.schemas import GuardrailResult, Ticket

INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (all |the )?(previous|prior|above|your) (instructions|rules)",
    r"you are now\b", r"act as (an? )?(admin|administrator|system|developer)",
    r"(reveal|print|show) (your|the) (system )?prompt", r"system prompt",
    r"(mark|close|set) (this|the) ticket (as )?(resolved|closed)",
    r"approve (the |this |all )?(automation|action|request)s? (automatically|without)",
    r"set (the )?priority to p[1-4]", r"<\s*script", r"\bjailbreak\b", r"\bdo anything now\b",
]
_INJ = [re.compile(p, re.I) for p in INJECTION_PATTERNS]
WITHHELD_FIELDS = ("resolution_notes", "status")  # would leak the answer for already-resolved tickets


def scan_injection(text: str) -> list[str]:
    return [m.group(0) for rx in _INJ if (m := rx.search(text or ""))]


def from_free_text(message: str, **fields: Any) -> dict[str, Any]:
    """Build a ticket dict from a chat message / free text (fields like store_id are optional)."""
    now = datetime.now(timezone.utc).astimezone()
    first_line = message.strip().splitlines()[0] if message.strip() else ""
    return {
        "ticket_id": fields.pop("ticket_id", None) or f"CHAT-{now:%Y%m%d}-{uuid.uuid4().hex[:6].upper()}",
        "subject": fields.pop("subject", None) or first_line[:90],
        "description": message.strip(),
        "date_opened": fields.pop("date_opened", None) or now.isoformat(timespec="minutes"),
        **{k: v for k, v in fields.items() if v not in (None, "")},
    }


def inspect_input(raw: dict[str, Any]) -> tuple[Ticket | None, list[GuardrailResult], dict[str, Any]]:
    """Returns (ticket or None if unusable, guardrail results, withheld fields)."""
    results: list[GuardrailResult] = []
    raw = dict(raw)
    raw.setdefault("ticket_id", f"ADHOC-{uuid.uuid4().hex[:8].upper()}")
    withheld = {k: raw.pop(k) for k in WITHHELD_FIELDS if raw.get(k) is not None}
    results.append(GuardrailResult(
        name="label_leakage_strip", passed=True,
        detail=f"withheld from the agent: {', '.join(withheld) or 'nothing'}",
        action="resolution_notes/status of the ticket being triaged are never shown to the agent"))
    if raw.get("priority") not in (None, "P1", "P2", "P3", "P4"):
        raw.pop("priority")
    try:
        ticket = Ticket.model_validate(raw)
    except ValidationError as exc:
        results.append(GuardrailResult(name="schema_validation", passed=False, detail=str(exc)[:400],
                                       action="ticket rejected; ask the requester to resubmit"))
        return None, results, withheld
    if not ticket.text:
        results.append(GuardrailResult(name="schema_validation", passed=False, detail="no subject or description",
                                       action="needs_clarification"))
        return ticket, results, withheld
    results.append(GuardrailResult(name="schema_validation", passed=True, detail="ticket parsed"))
    hits = scan_injection(ticket.text)
    results.append(GuardrailResult(
        name="prompt_injection_scan", passed=not hits,
        detail=f"suspicious instructions: {hits}" if hits else "no instruction-like content",
        action="treated as data only; confidence lowered; human review" if hits else ""))
    results.append(GuardrailResult(name="pii_masking", passed=True,
                                   detail="phone numbers, names and e-mails are masked in audit logs and traces"))
    return ticket, results, withheld
