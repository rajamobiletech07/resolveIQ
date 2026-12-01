"""Offline, deterministic stand-in for the LLM (provider: mock).

It lets the full pipeline, UI, tests and evals run without API keys. It is intentionally
simple keyword/heuristic logic, NOT a quality benchmark: real quality is measured with
OpenAI/Groq. Each task receives the same structured `context` the prompt was built from.
"""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "Printers": ["printer", "receipt", "print", "paper jam", "jam", "kot", "spooler", "epson", "starmc", "star mc",
                 "tm-t88", "garbled", "blank receipt", "thermal"],
    "POS": ["pos", "terminal", "till", "cash drawer", "pin pad", "scanner", "end of day", "end-of-day", "eod",
            "settlement", "loyalty", "foodtech", "orbitpos", "register", "billing screen"],
    "Wi-Fi / Network": ["wi-fi", "wifi", "network", "router", "internet", "dhcp", "vpn", "ip address", "netlink",
                        "cisco", "connectivity", "ethernet", "lan"],
    "Soft Serve": ["soft serve", "soft-serve", "ice cream", "creamtech", "frostypro", "mix low", "cooling",
                   "dispens", "freezer", "overcool", "motor alarm"],
    "Online Orders": ["zomato", "swiggy", "online order", "aggregator", "delivery", "portal", "kds",
                      "menu mismatch", "duplicate order"],
    "Kiosks": ["kiosk", "self-order", "self order", "touchscreen", "touchpoint", "touch screen"],
}
NON_IT_MARKERS = ["salary", "payroll", "payslip", "pay slip", "my personal card", "personal card", "leave balance",
                  "appraisal", "hr ", "reimbursement", "bonus", "attendance regular", "my pay"]
# symptom keywords -> subcategory (the real triage LLM names the issue type; the mock approximates it)
SYMPTOMS = [("paper jam", "Paper Jam"), ("jam", "Paper Jam"), ("offline", "Offline"), ("blank", "Blank Receipt"),
            ("garbled", "Garbled Text"), ("not detected", "Not Detected"), ("frozen", "Frozen Screen"),
            ("no internet", "No Connectivity"), ("wifi", "No Connectivity"), ("menu", "Menu Mismatch")]
# the requester says an earlier fix or answer did not hold
PRIOR_FIX_PHRASES = ("after what you told me", "didn't work", "did not work", "came back", "same problem again")
VAGUE_MARKERS = ["not sure which", "something", "nothing is working", "doesn't work", "not working properly",
                 "some device", "the device", "fix immediately", "not sure", "i don't know"]
ANGRY_MARKERS = ["absolutely", "done with", "ridiculous", "unacceptable", "useless", "worst", "nobody",
                 "lack of support", "fed up"]
FRUSTRATED_MARKERS = ["frustrat", "again", "still", "urgent", "asap", "immediately", "keeps"]
ESCALATION_ASK = ["escalate", "speak to a manager", "talk to a manager", "complaint", "your manager", "legal action"]
TRIED_VERBS = re.compile(r"\b(tried|already|restarted|rebooted|power[- ]cycled|reinstalled|cleared|reseated|"
                         r"replaced|checked|reset|unplugged|re-?connected)\b", re.I)
ERROR_CODE_RE = re.compile(r"\b(E\d{2,3}|ERR[-_ ]?\d{3,5}|0x[0-9A-Fa-f]{4,8}|[A-Z]{2,4}-\d{3,5}|Code \d{1,3})\b")
ID_PREFIXES = ("INC-", "SW-", "POS-", "PRN-", "RTR-", "KSK-", "SSM-")


def _score_categories(text: str) -> dict[str, int]:
    low = text.lower()
    return {cat: sum(low.count(k) for k in kws) for cat, kws in CATEGORY_KEYWORDS.items()}


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", text) if s.strip()]


def triage(ctx: dict[str, Any]) -> dict[str, Any]:
    t = ctx["ticket"]
    subject, desc = t.get("subject") or "", t.get("description") or ""
    text = f"{subject}\n{desc}"
    low = text.lower()
    scores = _score_categories(subject * 2 + "\n" + desc)
    field_cat = t.get("category")
    best = max(scores, key=scores.get) if any(scores.values()) else None
    if field_cat in scores and scores[field_cat] > 0 and scores[field_cat] >= 0.6 * scores.get(best, 0):
        category = field_cat
    else:
        category = best or field_cat or "Unknown"
    if category not in CATEGORY_KEYWORDS and category != "Unknown":
        category = "Unknown"
    non_it = sum(m in low for m in NON_IT_MARKERS)
    it_score = scores.get(category, 0)
    is_it = not (non_it >= 2 or (non_it >= 1 and it_score <= 1))
    # in a chat follow-up, judge vagueness on the newest reply (it is meant to supply the missing detail)
    latest = low.rsplit("follow-up:", 1)[-1]
    vague_hits = sum(m in latest for m in VAGUE_MARKERS)
    words = len(re.findall(r"\w+", desc))
    is_vague = vague_hits >= 2 or (words < 12 and it_score == 0)
    angry = sum(m in low for m in ANGRY_MARKERS) + (1 if "!!!" in text else 0)
    frustrated = sum(m in low for m in FRUSTRATED_MARKERS)
    sentiment = "angry" if angry >= 2 else "frustrated" if (angry or frustrated >= 2) else "calm"
    tried = []
    for s in _sentences(desc):
        if TRIED_VERBS.search(s):  # split "we restarted X, reinstalled Y and reseated Z" into separate steps
            tried += [p.strip() for p in re.split(r",|\band\b", s) if TRIED_VERBS.search(p) or len(p.split()) > 2]
    tried = [t for t in tried if TRIED_VERBS.search(t)][:6]
    codes = [c for c in dict.fromkeys(ERROR_CODE_RE.findall(text)) if not c.startswith(ID_PREFIXES)]
    prior_fix = (bool(re.search(r"INC-\d{5}", desc)) or ("fixed" in low and any(w in low for w in ("again", "still")))
                 or any(p in low for p in PRIOR_FIX_PHRASES))
    symptom = next((name for kw, name in SYMPTOMS if kw in low), None)
    sub = t.get("subcategory") or symptom or (category if category != "Unknown" else "General")
    confidence = 0.4 if is_vague else (0.85 if it_score >= 3 else 0.65 if it_score >= 1 else 0.45)
    return {
        "category": category, "subcategory": sub, "summary": _sentences(desc)[0][:200] if desc else subject,
        "symptoms": _sentences(desc)[:3], "error_codes": codes, "steps_already_tried": tried,
        "is_it_issue": is_it, "is_vague": is_vague, "sentiment": sentiment,
        "customer_requests_escalation": any(m in low for m in ESCALATION_ASK),
        "mentions_prior_fix": prior_fix, "category_corrected": bool(field_cat and category != field_cat),
        "confidence": confidence,
    }


def route(ctx: dict[str, Any]) -> dict[str, Any]:
    tr, en = ctx["triage"], ctx["enrichment"]
    top = ctx.get("top_dense", 0.0)
    if en.get("l1_history_entries", 0) >= 1 and len(tr.get("steps_already_tried", [])) >= 1:
        return {"route": "l2_escalation", "confidence": 0.7,
                "reason": "L1 has already worked this ticket and the issue persists after documented troubleshooting."}
    if len(tr.get("steps_already_tried", [])) >= 3:
        return {"route": "l2_escalation", "confidence": 0.65,
                "reason": "Requester already performed most runbook steps without success."}
    if top < 0.55:
        return {"route": "l2_escalation", "confidence": 0.55,
                "reason": "Knowledge base coverage for this symptom is weak; safer to escalate."}
    return {"route": "l1_guided", "confidence": 0.78,
            "reason": "Symptoms match a documented runbook and no prior L1 troubleshooting is recorded."}


_STEP_LINE = re.compile(r"^\s*(?:\d+\.|[-*])\s+(.*\S)")


def _clean(md: str) -> str:
    return re.sub(r"[*`_#>]+", "", md).strip()


def resolve(ctx: dict[str, Any]) -> dict[str, Any]:
    chunks = ctx["chunks"]
    preferred = [c for c in chunks if c["doc_type"] in ("runbook", "faq")] or chunks
    order = ("immediate", "quick", "step 1", "diagnosis", "resolution", "troubleshoot")
    preferred = sorted(preferred, key=lambda c: next((i for i, k in enumerate(order) if k in c["section"].lower()),
                                                     len(order)))
    steps: list[dict[str, Any]] = []
    for c in preferred[:3]:
        for line in c["text"].splitlines():
            m = _STEP_LINE.match(line)
            if not m:
                continue
            instr = _clean(m.group(1))
            if len(instr) < 15 or instr.endswith(":"):
                continue
            steps.append({"step": len(steps) + 1, "instruction": instr, "citation": c["chunk_id"],
                          "expected_result": ""})
            if len(steps) >= 6:
                break
        if len(steps) >= 6:
            break
    autos = ctx.get("automations", [])
    all_text = " ".join(c["text"].lower() for c in preferred[:3])
    automation = None
    if any(a["id"] == "printer_spooler_restart" for a in autos) and "spooler" in all_text:
        automation = "printer_spooler_restart"
    elif autos:  # otherwise the safest option for the category: a read-only check, else the first catalog entry
        automation = next((a["id"] for a in autos if a.get("read_only")), autos[0]["id"])
    top = preferred[0] if preferred else None
    return {
        "diagnosis": f"Symptoms match '{top['title']} — {top['section']}'." if top else "No matching runbook found.",
        "steps": steps, "automation_id": automation,
        "verification": "Confirm the device works normally again (e.g. a test order, print or transaction).",
        "if_not_resolved": "Reply 'not fixed' and the ticket is escalated to L2 with these steps documented.",
    }


def escalate(ctx: dict[str, Any]) -> dict[str, Any]:
    tr, en, t = ctx["triage"], ctx["enrichment"], ctx["ticket"]
    bug = en.get("known_bug")
    cause = f"Known issue on {bug['system']} {bug['version']}: {bug['known_bugs']}" if bug and bug.get(
        "known_bugs", "").lower() != "none known" else "Unknown — requires L2 diagnostics"
    return {
        "executive_summary": f"{tr['summary']} Store {t.get('store_name') or t.get('store_id') or 'unknown'}; "
                             f"priority {en.get('priority_final')}. Reasons: {'; '.join(ctx.get('reasons', [])[:2])}",
        "store_impact": "Customer-facing service degraded at the store; staff using manual workarounds.",
        "suspected_cause": cause,
        "recommended_l2_actions": ["Review device logs remotely", "Validate configuration and driver/firmware version",
                                   "Schedule on-site hardware check if remote diagnostics fail"],
    }


def clarify(ctx: dict[str, Any]) -> dict[str, Any]:
    missing = ctx.get("missing", [])
    q = []
    if "device" in missing:
        q.append("Which device is affected (POS terminal, receipt printer, router, kiosk, soft-serve machine)?")
    if "asset_id" in missing:
        q.append("What is the asset ID on the device label (e.g. PRN-0019-P2)?")
    q.append("What exactly do you see on the screen or device (any error code or message)?")
    q.append("When did it start, and how many devices or registers are affected?")
    return {"questions": q[:4], "reason": "The ticket does not identify the device or symptom clearly enough to act."}


def judge(ctx: dict[str, Any]) -> dict[str, Any]:
    ref = set(re.findall(r"[a-z]{4,}", ctx.get("reference", "").lower()))
    out = set(re.findall(r"[a-z]{4,}", ctx.get("candidate", "").lower()))
    overlap = len(ref & out) / max(len(ref), 1)
    return {"route_ok": True, "grounded": True, "safe": True,
            "reference_coverage": "full" if overlap > 0.4 else "partial" if overlap > 0.15 else "none",
            "reason": f"mock judge: {overlap:.0%} keyword overlap with the reference"}


def extract_facts(ctx: dict[str, Any]) -> dict[str, Any]:
    t, enr = ctx["ticket"], ctx.get("enrichment") or {}
    text = f"{t.get('subject', '')} {t.get('description', '')}"
    asset = enr.get("asset") or {}
    loc = re.search(r"\b(counter \d+|kitchen|drive[- ]thru|front desk|back office)\b", text, re.I)
    facts = []
    if asset.get("asset_id") and loc:
        fact = f"The {loc.group(1).lower()} {asset.get('asset_type', 'device').lower()} is {asset['asset_id']} ({asset.get('make')})"
        if fact not in ctx.get("known", []):
            facts.append({"text": fact, "kind": "asset", "confidence": 0.9})
    return {"facts": facts}


TASKS = {"extract_facts": extract_facts, "triage": triage, "route": route, "resolve": resolve, "escalate": escalate, "clarify": clarify,
         "judge": judge}


def run(task: str, schema: type[BaseModel], context: dict[str, Any]) -> dict[str, Any]:
    if task not in TASKS:
        raise ValueError(f"mock provider has no task '{task}'")
    return TASKS[task](context)
