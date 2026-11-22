"""Confidence gate: one explainable number combining classifier, router and retrieval signals,
minus penalties for risk flags. Below the threshold, an L1 answer goes to human review."""
from __future__ import annotations

from typing import Any

WEIGHTS = {"triage": 0.3, "router": 0.4, "retrieval": 0.3}
PENALTIES = {
    "prompt_injection": 0.20,
    "asset_category_mismatch": 0.10,
    "asset_not_in_cmdb": 0.05,
    "category_corrected": 0.05,
    "steps_dropped_by_guardrail": 0.10,
}


def retrieval_signal(top_dense: float) -> float:
    """bge-small cosine ~0.45 (unrelated) .. ~0.85 (near-identical); map to 0..1."""
    return max(0.0, min(1.0, (top_dense - 0.45) / 0.35))


def combine(triage_conf: float, router_conf: float, top_dense: float, flags: list[str]) -> tuple[float, dict[str, Any]]:
    parts = {
        "triage": round(triage_conf, 3),
        "router": round(router_conf, 3),
        "retrieval": round(retrieval_signal(top_dense), 3),
    }
    score = sum(WEIGHTS[k] * v for k, v in parts.items())
    applied = {f: PENALTIES[f] for f in flags if f in PENALTIES}
    score = max(0.0, min(1.0, score - sum(applied.values())))
    return round(score, 3), {"components": parts, "weights": WEIGHTS, "penalties": applied}
