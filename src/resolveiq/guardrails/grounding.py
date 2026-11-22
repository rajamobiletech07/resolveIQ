"""Output guardrail: every guidance step must be grounded in a retrieved KB chunk.

Two checks per step (cheap, deterministic, explainable):
  1. citation check: the cited chunk_id must be one of the chunks actually retrieved
  2. support check: lexical overlap between the instruction and the cited chunk text
Ungrounded steps are removed. If too few grounded steps remain, the ticket is downgraded
to L2 escalation instead of sending the store manager made-up instructions.
"""
from __future__ import annotations

import re

from resolveiq.schemas import GuardrailResult, Guidance, GuidanceStep, RetrievedChunk

STOP = set("""a an the and or to of in on for with at by from is are be this that it as if then your you
the into out up down not no yes can will should must any all each its their them they was were has have
had do does did so than too very just also via per""".split())
_W = re.compile(r"[a-z0-9]+")


def content_tokens(text: str) -> set[str]:
    return {w for w in _W.findall((text or "").lower()) if w not in STOP and len(w) > 2}


MIN_SHARED_TOKENS = 2   # a single shared word ("print") is not evidence of support


def support_score(instruction: str, chunk_text: str) -> float:
    inst = content_tokens(instruction)
    if not inst:
        return 0.0
    shared = inst & content_tokens(chunk_text)
    if len(shared) < min(MIN_SHARED_TOKENS, len(inst)):
        return 0.0
    return len(shared) / len(inst)


def resolve_citation(citation: str, chunks: dict[str, RetrievedChunk]) -> RetrievedChunk | None:
    citation = (citation or "").strip().strip("[]()")
    if citation in chunks:
        return chunks[citation]
    # tolerate a doc-level citation ("runbooks/printer-offline.md") -> first retrieved chunk of that doc
    return next((c for cid, c in chunks.items() if cid.split("#")[0] == citation.split("#")[0]), None)


def check_grounding(guidance: Guidance, retrieved: list[RetrievedChunk], min_overlap: float
                    ) -> tuple[list[GuidanceStep], list[dict], GuardrailResult]:
    by_id = {c.chunk_id: c for c in retrieved}
    kept: list[GuidanceStep] = []
    dropped: list[dict] = []
    for step in guidance.steps:
        chunk = resolve_citation(step.citation, by_id)
        if chunk is None:
            dropped.append({"step": step.instruction, "why": f"citation '{step.citation}' not in retrieved context"})
            continue
        score = support_score(step.instruction, chunk.text)
        if score < min_overlap:
            dropped.append({"step": step.instruction, "why": f"weak support in cited chunk (overlap {score:.2f})"})
            continue
        kept.append(step.model_copy(update={"citation": chunk.chunk_id, "step": len(kept) + 1}))
    total = len(guidance.steps)
    rate = len(kept) / total if total else 0.0
    result = GuardrailResult(
        name="grounding_check", passed=bool(total) and not dropped,
        detail=f"{len(kept)}/{total} steps grounded ({rate:.0%})" + (f"; dropped: {dropped}" if dropped else ""),
        action="ungrounded steps removed" if dropped else "")
    return kept, dropped, result
