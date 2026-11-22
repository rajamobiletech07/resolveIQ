"""Smoke-test the LLM providers once you have added keys: latency, schema validity, and fallback.

    uv run python scripts/bench_llm.py
"""
from __future__ import annotations

import json
import time

from resolveiq.config import load_settings
from resolveiq.llm.provider import LLMGateway, LLMUnavailable
from resolveiq.schemas import TriageResult
from resolveiq.agents.prompts import TRIAGE_SYSTEM, ticket_block

SAMPLE = {"ticket_id": "BENCH-1", "subject": "Receipt printer offline at counter 2",
          "description": "The Epson receipt printer PRN-0019-P2 shows offline in the POS since 12:10. Power cycled once."}


def probe(provider: str, tier: str) -> dict:
    s = load_settings(overrides={"llm.provider": provider, "llm.fallback_provider": "none"})
    gw = LLMGateway(s)
    ready, why = gw.provider_ready(provider)
    if not ready:
        return {"provider": provider, "tier": tier, "ok": False, "detail": why}
    t = time.perf_counter()
    try:
        r = gw.structured(task="triage", tier=tier, schema=TriageResult, system=TRIAGE_SYSTEM,
                          user=ticket_block(SAMPLE), context={"ticket": SAMPLE})
        return {"provider": provider, "tier": tier, "model": r.model, "ok": True,
                "latency_s": round(time.perf_counter() - t, 2), "tokens": r.tokens_in + r.tokens_out,
                "category": r.value.category}
    except LLMUnavailable as exc:
        return {"provider": provider, "tier": tier, "ok": False, "detail": str(exc)[:300]}


def main() -> None:
    for provider in ("openai", "groq"):
        for tier in ("fast", "reasoning"):
            print(json.dumps(probe(provider, tier)))
    # forced fallback: a primary that cannot work must hand over to the fallback
    s = load_settings(overrides={"llm.providers.openai.models.fast": "<invalid>"})
    gw = LLMGateway(s)
    try:
        r = gw.structured(task="triage", tier="fast", schema=TriageResult, system=TRIAGE_SYSTEM,
                          user=ticket_block(SAMPLE), context={"ticket": SAMPLE})
        print(json.dumps({"forced_fallback": "ok", "answered_by": r.provider, "fallback_used": r.fallback_used}))
    except LLMUnavailable as exc:
        print(json.dumps({"forced_fallback": "no provider available", "detail": str(exc)[:300]}))


if __name__ == "__main__":
    from resolveiq.observability import tracing

    try:
        main()
    finally:
        tracing.shutdown()
