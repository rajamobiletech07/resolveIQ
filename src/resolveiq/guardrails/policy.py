"""Policy guardrails: forbidden actions and automation allowlist."""
from __future__ import annotations

from typing import Any

from resolveiq.schemas import GuardrailResult, GuidanceStep


def check_forbidden_actions(steps: list[GuidanceStep], forbidden: list[str]) -> tuple[list[GuidanceStep], GuardrailResult]:
    kept, removed = [], []
    for s in steps:
        low = s.instruction.lower()
        hit = next((term for term in forbidden if term in low), None)
        if hit:
            removed.append(f"'{s.instruction[:80]}' ({hit})")
        else:
            kept.append(s.model_copy(update={"step": len(kept) + 1}))
    return kept, GuardrailResult(
        name="forbidden_action_policy", passed=not removed,
        detail=f"removed human-only actions: {removed}" if removed else "no forbidden actions in guidance",
        action="removed steps are listed for the L1/L2 engineer instead" if removed else "")


def check_automation(automation_id: str | None, catalog: Any, category: str) -> tuple[str | None, GuardrailResult]:
    if not automation_id:
        return None, GuardrailResult(name="automation_allowlist", passed=True, detail="no automation proposed")
    item = catalog.get(automation_id)
    if item is None:
        return None, GuardrailResult(name="automation_allowlist", passed=False,
                                     detail=f"'{automation_id}' is not in the pre-approved catalog",
                                     action="automation dropped")
    if category not in item["categories"]:
        return None, GuardrailResult(name="automation_allowlist", passed=False,
                                     detail=f"'{automation_id}' is not approved for category {category}",
                                     action="automation dropped")
    return automation_id, GuardrailResult(name="automation_allowlist", passed=True,
                                          detail=f"'{automation_id}' is pre-approved (risk {item['risk']}); needs human click")
