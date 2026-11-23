"""LangGraph state shared by all nodes. Lists annotated with operator.add are append-only
(each node adds its trace entry / guardrail results; nothing is overwritten)."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    # run control
    run_id: str
    source: str                      # chat | ticket | batch | eval | cli
    hitl_mode: str                   # interactive | auto_approve | auto_reject
    session_id: str                  # Langfuse session (chat conversation or approval thread)
    store_id: str | None             # memory namespace (resolved before the run)
    # input
    raw_ticket: dict[str, Any]
    ticket: dict[str, Any] | None
    withheld: dict[str, Any]
    injection_detected: bool
    # node outputs
    triage: dict[str, Any]
    enrichment: dict[str, Any]
    memory: dict[str, Any]           # recalled long-term store memory
    memory_update: dict[str, Any]    # what this run saved to memory
    retrieval_query: str
    retrieved: list[dict[str, Any]]
    routing: dict[str, Any]
    proposed_route: str              # route decided before any human review (used for evals)
    route: str                       # current/final route
    guidance: dict[str, Any] | None
    escalation: dict[str, Any] | None
    clarification: dict[str, Any] | None
    redirect: dict[str, Any] | None
    confidence: float
    confidence_detail: dict[str, Any]
    hitl: dict[str, Any]
    actions: list[dict[str, Any]]
    requester_message: str
    work_note: str
    status: str
    # append-only logs
    guardrails: Annotated[list[dict[str, Any]], operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]
    llm_calls: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]


def llm_meta(res: Any, task: str) -> dict[str, Any]:
    return {"task": task, "provider": res.provider, "model": res.model, "tokens_in": res.tokens_in,
            "tokens_out": res.tokens_out, "latency_ms": round(res.latency_ms), "fallback_used": res.fallback_used}
