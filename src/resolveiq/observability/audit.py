"""Append-only audit log in SQLite: every node, LLM call, tool call, guardrail and human decision.

This is the system of record for "what did the agent do and why" (auditability requirement),
and the source for latency, cost, fallback-rate and guardrail-trigger metrics.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from resolveiq.guardrails.pii import masked_json

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    run_id TEXT NOT NULL,
    ticket_id TEXT,
    node TEXT NOT NULL,
    kind TEXT NOT NULL,          -- node | llm | tool | guardrail | hitl | error
    status TEXT,                 -- ok | fail | fallback | pending | approved | rejected
    duration_ms REAL,
    provider TEXT,
    model TEXT,
    tokens_in INTEGER,
    tokens_out INTEGER,
    cost_usd REAL,
    payload TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    ticket_id TEXT,
    started_at TEXT,
    finished_at TEXT,
    route TEXT,
    proposed_route TEXT,
    confidence REAL,
    priority TEXT,
    category TEXT,
    status TEXT,
    duration_ms REAL,
    tokens_in INTEGER,
    tokens_out INTEGER,
    cost_usd REAL,
    providers TEXT,
    fallback_used INTEGER,
    guardrails_failed INTEGER,
    source TEXT,
    summary TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class AuditLog:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ---------------------------------------------------------------- writes
    def event(self, run_id: str, node: str, kind: str, *, ticket_id: str | None = None, status: str = "ok",
              duration_ms: float | None = None, provider: str | None = None, model: str | None = None,
              tokens_in: int | None = None, tokens_out: int | None = None, cost_usd: float | None = None,
              payload: Any = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO events (ts, run_id, ticket_id, node, kind, status, duration_ms, provider, model,"
                " tokens_in, tokens_out, cost_usd, payload) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (_now(), run_id, ticket_id, node, kind, status, duration_ms, provider, model,
                 tokens_in, tokens_out, cost_usd, masked_json(payload) if payload is not None else None),
            )
            self._conn.commit()

    @contextmanager
    def node(self, run_id: str, node: str, ticket_id: str | None = None) -> Iterator[dict[str, Any]]:
        """Time a graph node; the caller fills `out` with a summary payload."""
        out: dict[str, Any] = {}
        start = time.perf_counter()
        try:
            yield out
        except Exception as exc:  # noqa: BLE001 - logged then re-raised
            self.event(run_id, node, "error", ticket_id=ticket_id, status="fail",
                       duration_ms=(time.perf_counter() - start) * 1000, payload={"error": repr(exc)})
            raise
        self.event(run_id, node, "node", ticket_id=ticket_id, status=out.pop("_status", "ok"),
                   duration_ms=(time.perf_counter() - start) * 1000, payload=out or None)

    def start_run(self, run_id: str, ticket_id: str, source: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO runs (run_id, ticket_id, started_at, status, source) VALUES (?,?,?,?,?)",
                (run_id, ticket_id, _now(), "running", source),
            )
            self._conn.commit()

    def finish_run(self, run_id: str, **fields: Any) -> None:
        totals = self._conn.execute(
            "SELECT COALESCE(SUM(tokens_in),0), COALESCE(SUM(tokens_out),0), COALESCE(SUM(cost_usd),0),"
            " GROUP_CONCAT(DISTINCT provider), SUM(CASE WHEN status='fallback' THEN 1 ELSE 0 END),"
            " SUM(CASE WHEN kind='guardrail' AND status='fail' THEN 1 ELSE 0 END)"
            " FROM events WHERE run_id=?", (run_id,)).fetchone()
        started = self._conn.execute("SELECT started_at FROM runs WHERE run_id=?", (run_id,)).fetchone()
        duration = None
        if started and started[0]:
            duration = (datetime.now(timezone.utc) - datetime.fromisoformat(started[0])).total_seconds() * 1000
        data = {
            "finished_at": _now(), "duration_ms": duration, "tokens_in": totals[0], "tokens_out": totals[1],
            "cost_usd": totals[2], "providers": totals[3], "fallback_used": int((totals[4] or 0) > 0),
            "guardrails_failed": totals[5] or 0, **fields,
        }
        if isinstance(data.get("summary"), (dict, list)):
            data["summary"] = json.dumps(data["summary"], default=str)
        cols = ", ".join(f"{k}=?" for k in data)
        with self._lock:
            self._conn.execute(f"UPDATE runs SET {cols} WHERE run_id=?", (*data.values(), run_id))
            self._conn.commit()

    # ---------------------------------------------------------------- reads
    def events_df(self, run_id: str | None = None, limit: int = 500) -> pd.DataFrame:
        if run_id:
            return pd.read_sql_query("SELECT * FROM events WHERE run_id=? ORDER BY id", self._conn, params=(run_id,))
        return pd.read_sql_query("SELECT * FROM events ORDER BY id DESC LIMIT ?", self._conn, params=(limit,))

    def runs_df(self, limit: int = 200) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", self._conn, params=(limit,))

    def run_summary(self, run_id: str) -> dict[str, Any] | None:
        cur = self._conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,))
        row = cur.fetchone()
        if not row:
            return None
        return dict(zip([c[0] for c in cur.description], row))
