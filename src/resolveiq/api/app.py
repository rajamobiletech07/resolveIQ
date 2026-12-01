"""ResolveIQ REST API (FastAPI) — used by the React frontend (resolveIQfrontend).

    uv run main.py api                       # http://localhost:8000 · docs at /docs
    uv run uvicorn resolveiq.api.app:app --port 8000

Every endpoint is under /api. CORS origins: RESOLVEIQ_CORS_ORIGINS (comma separated, default the Vite dev server).
No authentication in the POC (see docs/API.md); put the API behind the platform's SSO gateway in production.
"""
from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from resolveiq import __version__
from resolveiq.api import runtime
from resolveiq.api.runtime import RUN_LOCK, clean, engine, outcome_json, records
from resolveiq.observability import tracing
from resolveiq.test_messages import TEST_MESSAGES

Provider = Literal["openai", "groq", "mock"]


log = logging.getLogger("uvicorn.error")   # prints next to uvicorn's own startup lines


@asynccontextmanager
async def lifespan(_: FastAPI):
    if os.getenv("RESOLVEIQ_API_LAZY_LOAD", "").lower() not in ("1", "true"):
        from resolveiq.config import load_settings
        from resolveiq.platform_sim.kb_index import KBIndex

        t0 = time.perf_counter()
        if not KBIndex(load_settings()).is_built():
            log.warning("Knowledge base not ingested yet: embedding it now (about 3-4 minutes, no output until done). "
                        "Next time run `uv run main.py ingest` before starting the API.")
        log.info("Loading platform data, embedding models and the knowledge base ...")
        runtime.base_services()      # warm the KB index and embedding models before the first request
        log.info("ResolveIQ ready in %.0f s", time.perf_counter() - t0)
    yield
    tracing.shutdown()


app = FastAPI(title="ResolveIQ API", version=__version__, lifespan=lifespan,
              description="Agentic L1 IT-support copilot on a simulated phData Intelligence Platform.")
_origins = [o.strip() for o in os.getenv("RESOLVEIQ_CORS_ORIGINS",
                                         "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(Exception)
async def _unhandled(_, exc: Exception) -> JSONResponse:  # never leak a stack trace to the browser
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


def _engine(provider: str | None):
    try:
        return engine(provider)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


# ----------------------------------------------------------------------------- request models
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    session_id: str | None = Field(None, max_length=80)
    previous_text: str | None = Field(None, max_length=16000,
                                      description="Text of the conversation so far when the agent asked a question")
    store_id: str | None = Field(None, max_length=20)
    asset_id: str | None = Field(None, max_length=30)
    requester: str | None = Field(None, max_length=80)
    provider: Provider | None = None


class TicketRunRequest(BaseModel):
    ticket: dict[str, Any]
    hitl_mode: Literal["interactive", "auto_approve", "auto_reject"] = "interactive"
    provider: Provider | None = None


class ResumeRequest(BaseModel):
    approved: bool
    reviewer: str = Field("L1 agent", min_length=1, max_length=80)
    note: str = Field("", max_length=1000)
    session_id: str | None = None
    provider: Provider | None = None


class BatchRequest(BaseModel):
    tickets: list[dict[str, Any]] = Field(min_length=1, max_length=200)
    hitl_mode: Literal["auto_approve", "auto_reject"] = "auto_reject"
    provider: Provider | None = None


# ----------------------------------------------------------------------------- platform
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "version": __version__}


@app.get("/api/status")
def status(provider: Provider | None = None) -> dict[str, Any]:
    eng = _engine(provider)
    svc = eng.svc
    return clean({
        "version": __version__,
        "provider": eng.settings.llm.provider,
        "providers": list(runtime.PROVIDERS),
        "llm": svc.llm.status(),
        "tracing": tracing.enabled(),
        "kb": svc.kb.stats(),
        "dataset": {"tickets": len(svc.data.tickets), "labeled": len(svc.data.labels()),
                    "stores": len(svc.data.query("select store_id from stores")),
                    "assets": len(svc.data.query("select asset_id from assets"))},
        "pilot": list(eng.settings.pilot.deep_categories),
        "storage": {
            "duckdb": str(eng.settings.paths.platform_db) if eng.settings.paths.platform_db else "in-memory",
            "qdrant": eng.settings.retrieval.qdrant_url if eng.settings.retrieval.qdrant_mode == "server" else "embedded (in-memory)",
            "collection": eng.settings.retrieval.collection,
            "sqlite": {"itsm": str(eng.settings.observability.itsm_db), "audit": str(eng.settings.observability.audit_db),
                       "checkpoints": str(eng.settings.observability.checkpoint_db), "memory": str(eng.settings.memory.db)},
        },
        "evals": {"provider": eng.settings.evals.provider,
                  "models": eng.settings.evals.models.model_dump() if eng.settings.evals.models else None},
        "memory": {"enabled": eng.settings.memory.enabled, "sources": list(eng.settings.memory.sources),
                   "ttl_days": eng.settings.memory.ttl_days,
                   "repeat_issue_window_days": eng.settings.memory.repeat_issue_window_days},
        "pending_approvals": len(svc.itsm.pending_approvals()),
    })


@app.get("/api/test-messages")
def test_messages() -> list[dict[str, str]]:
    return TEST_MESSAGES


# ----------------------------------------------------------------------------- agent runs
@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    eng = _engine(req.provider)
    text = f"{req.previous_text}\n\nFollow-up: {req.message}" if req.previous_text else req.message
    with RUN_LOCK:
        out = eng.run_text(text, source="chat", hitl_mode="interactive", session_id=req.session_id,
                           store_id=req.store_id or None, asset_id=req.asset_id or None,
                           submitted_by=req.requester or None)
    body = outcome_json(out)
    body["pending_text"] = text if out.state.get("route") == "needs_clarification" else None
    return body


@app.post("/api/tickets/run")
def run_ticket(req: TicketRunRequest) -> dict[str, Any]:
    if not (req.ticket.get("description") or req.ticket.get("subject")):
        raise HTTPException(422, "ticket needs at least a subject or a description")
    eng = _engine(req.provider)
    with RUN_LOCK:
        out = eng.run(req.ticket, source="api", hitl_mode=req.hitl_mode)
    return outcome_json(out)


@app.get("/api/runs/{thread_id}")
def get_run(thread_id: str, provider: Provider | None = None) -> dict[str, Any]:
    eng = _engine(provider)
    out = eng.get(thread_id)
    if not out.state:
        raise HTTPException(404, f"run {thread_id} not found")
    return outcome_json(out)


@app.post("/api/runs/{thread_id}/resume")
def resume(thread_id: str, req: ResumeRequest) -> dict[str, Any]:
    eng = _engine(req.provider)
    current = eng.get(thread_id)
    if not current.state:
        raise HTTPException(404, f"run {thread_id} not found")
    if current.status != "awaiting_approval":
        raise HTTPException(409, f"run {thread_id} is not waiting for approval")
    with RUN_LOCK:
        out = eng.resume(thread_id, approved=req.approved, reviewer=req.reviewer, note=req.note,
                         session_id=req.session_id)
    return outcome_json(out)


@app.post("/api/batch", status_code=202)
def start_batch(req: BatchRequest) -> dict[str, Any]:
    job = runtime.start_batch(req.tickets, req.provider or runtime.default_provider(), req.hitl_mode)
    return {"job_id": job.id, "total": job.total}


@app.get("/api/batch/{job_id}")
def batch_status(job_id: str) -> dict[str, Any]:
    job = runtime.get_job(job_id)
    if job is None:
        raise HTTPException(404, f"batch {job_id} not found")
    return clean(job.__dict__)


# ----------------------------------------------------------------------------- dataset (labeled tickets)
@app.get("/api/dataset/tickets")
def dataset_tickets(category: str | None = None,
                    kind: Literal["all", "labeled", "chaos"] = "all") -> dict[str, Any]:
    data = runtime.base_services().data
    labels = data.labels()
    index = {r["ticket_id"]: r for r in data.train_index()}
    rows = []
    for tid, t in sorted(data.tickets.items()):
        chaos = index.get(tid, {}).get("chaos_type") or None
        if category and t.get("category") != category:
            continue
        if (kind == "labeled" and tid not in labels) or (kind == "chaos" and not chaos):
            continue
        rows.append({"ticket_id": tid, "subject": t.get("subject"), "category": t.get("category"),
                     "priority": t.get("priority"), "store_id": t.get("store_id"),
                     "labeled": tid in labels, "chaos_type": chaos})
    cats = sorted({t.get("category") for t in data.tickets.values() if t.get("category")})
    return {"categories": cats, "tickets": rows}


@app.get("/api/dataset/tickets/{ticket_id}")
def dataset_ticket(ticket_id: str) -> dict[str, Any]:
    data = runtime.base_services().data
    raw = data.get_ticket(ticket_id)
    if raw is None:
        raise HTTPException(404, f"ticket {ticket_id} not found")
    label = data.labels().get(ticket_id)
    keep = ("correct_routing", "relevant_kb_docs", "should_escalate", "escalation_reason",
            "correct_resolution_summary", "evaluator_notes")
    return clean({"ticket": raw, "label": {k: label.get(k) for k in keep} if label else None})


# ----------------------------------------------------------------------------- approvals, ITSM, audit
@app.get("/api/approvals")
def approvals(status: Literal["pending", "all"] = "pending") -> list[dict[str, Any]]:
    itsm = runtime.base_services().itsm
    rows = itsm.pending_approvals() if status == "pending" else records(itsm.df("approvals"))
    for r in rows:
        r["reasons"] = json.loads(r["reasons"]) if isinstance(r.get("reasons"), str) else r.get("reasons")
        r["proposal"] = json.loads(r["proposal"]) if isinstance(r.get("proposal"), str) else r.get("proposal")
    return clean(rows)


@app.get("/api/itsm/{table}")
def itsm_table(table: Literal["tickets", "comments", "notifications", "automation_runs"],
               ticket_id: str | None = None, limit: int = Query(200, ge=1, le=1000)) -> list[dict[str, Any]]:
    df = runtime.base_services().itsm.df(table, ticket_id=ticket_id, limit=limit)
    if "payload" in df:
        df = df.drop(columns=["payload"])
    return records(df)


@app.get("/api/audit/runs")
def audit_runs(limit: int = Query(200, ge=1, le=1000)) -> dict[str, Any]:
    df = runtime.base_services().audit.runs_df(limit)
    done = df[df["status"] != "running"] if len(df) else df
    summary = {"runs": len(df),
               "median_latency_s": round(float(done["duration_ms"].median()) / 1000, 1)
               if len(done) and pd.notna(done["duration_ms"].median()) else None,
               "fallback_rate": round(100 * float(done["fallback_used"].fillna(0).mean()), 1) if len(done) else None,
               "cost_usd": round(float(done["cost_usd"].fillna(0).sum()), 4) if len(done) else 0}
    return {"summary": clean(summary), "runs": records(df)}


@app.get("/api/audit/events")
def audit_events(run_id: str | None = None, limit: int = Query(500, ge=1, le=2000)) -> list[dict[str, Any]]:
    return records(runtime.base_services().audit.events_df(run_id, limit))


# ----------------------------------------------------------------------------- long-term memory
@app.get("/api/memory/stores")
def memory_stores() -> list[str]:
    return runtime.base_services().memory.stores()


@app.get("/api/memory/{store_id}")
def memory_store(store_id: str) -> dict[str, Any]:
    mem = runtime.base_services().memory
    return clean({"store_id": store_id, "facts": mem.list(store_id, "facts"), "episodes": mem.list(store_id, "episodes")})


@app.delete("/api/memory/{store_id}/{kind}/{key}", status_code=204)
def memory_delete(store_id: str, kind: Literal["facts", "episodes"], key: str) -> None:
    runtime.base_services().memory.delete(store_id, kind, key)


@app.delete("/api/memory/{store_id}")
def memory_forget(store_id: str) -> dict[str, int]:
    return {"deleted": runtime.base_services().memory.forget_store(store_id)}


# ----------------------------------------------------------------------------- evals (read-only)
def _reports_dir():
    return runtime.base_services().settings.runtime_dir / "eval" / "reports"


@app.get("/api/evals/reports")
def eval_reports() -> list[dict[str, Any]]:
    d = _reports_dir()
    out = []
    for p in sorted(d.glob("*/metrics.json"), reverse=True) if d.exists() else []:
        m = json.loads(p.read_text())
        out.append({"name": p.parent.name, "split": m.get("split"), "provider": m.get("provider"),
                    "n": m.get("n"), "scored": m.get("scored"), "routing_accuracy": m.get("routing_accuracy"),
                    "stopped_early": m.get("stopped_early")})
    return clean(out)


@app.get("/api/evals/reports/{name}")
def eval_report(name: str) -> dict[str, Any]:
    d = _reports_dir()
    path = (d / name).resolve()
    if path.parent != d.resolve() or not (path / "metrics.json").exists():   # no path traversal
        raise HTTPException(404, f"report {name} not found")
    results = path / "results.csv"
    metrics = json.loads((path / "metrics.json").read_text())
    targets = metrics.get("targets") or runtime.base_services().settings.evals.targets   # targets of that run
    return clean({"name": name, "metrics": metrics, "targets": targets,
                  "results": records(pd.read_csv(results)) if results.exists() else []})
