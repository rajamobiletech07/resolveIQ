"""Process-wide runtime for the REST API: shared platform services, one engine per LLM provider, batch jobs.

Agent runs are serialised with RUN_LOCK. The simulated platform (DuckDB connection, SQLite checkpointer) is shared
by every engine and is not safe for concurrent graph runs; reads (ITSM, audit, memory, dataset) do not take the lock.
A production deployment would run the agent behind a queue with one worker per engine instead.
"""
from __future__ import annotations

import dataclasses
import json
import math
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

import pandas as pd

from resolveiq.config import load_settings
from resolveiq.engine import ResolveIQ, RunOutcome
from resolveiq.llm.provider import LLMGateway
from resolveiq.services import Services, build_services

PROVIDERS = ("openai", "groq", "mock")
RUN_LOCK = threading.Lock()

_base: Services | None = None
_engines: dict[str, ResolveIQ] = {}
_init_lock = threading.Lock()


def base_services() -> Services:
    """Data, KB index, ITSM, audit and memory — loaded once (first load ~20 s: embedding models + KB cache)."""
    global _base
    with _init_lock:
        if _base is None:
            svc = build_services(load_settings())
            svc.kb._ensure_loaded()
            svc.kb._models()
            _base = svc
        return _base


def default_provider() -> str:
    return load_settings().llm.provider


def engine(provider: str | None = None) -> ResolveIQ:
    provider = provider or default_provider()
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}")
    base = base_services()
    with _init_lock:
        if provider not in _engines:
            settings = load_settings(overrides={"llm.provider": provider})
            svc = dataclasses.replace(base, settings=settings, llm=LLMGateway(settings, base.audit))
            _engines[provider] = ResolveIQ(services=svc)
        return _engines[provider]


# ----------------------------------------------------------------------------- JSON helpers
def clean(value: Any) -> Any:
    """Make agent state JSON-safe: NaN/inf → None, unknown objects → str."""
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean(v) for v in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if hasattr(value, "model_dump"):
        return clean(value.model_dump())
    return str(value)


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records", date_format="iso")) if len(df) else []


def outcome_json(out: RunOutcome) -> dict[str, Any]:
    s = out.state
    enr, esc = s.get("enrichment") or {}, s.get("escalation") or {}
    hitl = s.get("hitl") or {}
    return {
        "thread_id": out.thread_id,
        "status": out.status,
        "route": s.get("route"),
        "proposed_route": s.get("proposed_route"),
        "confidence": clean(s.get("confidence")),
        "priority_original": enr.get("priority_original"),
        "priority": esc.get("priority") or enr.get("priority_final"),
        "category": (s.get("triage") or {}).get("category"),
        "decided_by": (s.get("routing") or {}).get("decided_by"),
        "requester_message": s.get("requester_message"),
        "interrupt": clean(out.interrupt),
        "decision": clean(hitl.get("decision")),
        "trace_id": out.trace_id,
        "trace_url": out.trace_url,
        "state": clean(s),
    }


# ----------------------------------------------------------------------------- batch jobs
@dataclasses.dataclass
class BatchJob:
    id: str
    total: int
    provider: str
    hitl_mode: str
    status: str = "running"            # running | completed | failed
    done: int = 0
    rows: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    error: str | None = None
    started_at: str = dataclasses.field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


_jobs: dict[str, BatchJob] = {}


def batch_row(out: RunOutcome) -> dict[str, Any]:
    s = out.state
    return clean({
        "ticket_id": (s.get("ticket") or {}).get("ticket_id"), "thread_id": out.thread_id, "route": s.get("route"),
        "confidence": s.get("confidence"), "category": (s.get("triage") or {}).get("category"),
        "priority": (s.get("escalation") or {}).get("priority") or (s.get("enrichment") or {}).get("priority_final"),
        "rules": ",".join((s.get("routing") or {}).get("rule_hits", [])),
        "guardrails_failed": ",".join(g["name"] for g in s.get("guardrails", []) if not g.get("passed")),
        "reply": s.get("requester_message"), "trace_url": out.trace_url,
    })


def start_batch(tickets: list[dict[str, Any]], provider: str, hitl_mode: str,
                runner: Callable[[ResolveIQ, dict[str, Any]], RunOutcome] | None = None) -> BatchJob:
    job = BatchJob(id=f"batch-{uuid.uuid4().hex[:10]}", total=len(tickets), provider=provider, hitl_mode=hitl_mode)
    _jobs[job.id] = job
    eng = engine(provider)
    run = runner or (lambda e, t: e.run(t, source="batch", hitl_mode=hitl_mode))

    def work() -> None:
        try:
            for t in tickets:
                try:
                    with RUN_LOCK:
                        out = run(eng, t)
                    job.rows.append(batch_row(out))
                except Exception as exc:  # noqa: BLE001 - one bad ticket must not stop the batch
                    job.rows.append({"ticket_id": t.get("ticket_id"), "route": None, "error": str(exc)})
                job.done += 1
            job.status = "completed"
        except Exception as exc:  # noqa: BLE001
            job.status, job.error = "failed", str(exc)

    threading.Thread(target=work, name=job.id, daemon=True).start()
    return job


def get_job(job_id: str) -> BatchJob | None:
    return _jobs.get(job_id)
