"""Simulated ITSM + notification + automation endpoints of the Intelligence Platform.

Stands in for ServiceNow/JSM: the agent's write-backs (status, routing, work notes,
requester messages, L2/on-call notifications, approvals, automation runs) are real rows
you can inspect in the UI, but nothing leaves the machine.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY, store_id TEXT, subject TEXT, category TEXT, subcategory TEXT,
    priority TEXT, status TEXT, route TEXT, assigned_queue TEXT, confidence REAL,
    last_run_id TEXT, updated_at TEXT, payload TEXT
);
CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT, ts TEXT, author TEXT,
    visibility TEXT, body TEXT
);
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, ticket_id TEXT, recipient TEXT, subject TEXT, body TEXT
);
CREATE TABLE IF NOT EXISTS automation_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, ticket_id TEXT, automation_id TEXT, approved_by TEXT,
    status TEXT, result TEXT
);
CREATE TABLE IF NOT EXISTS approvals (
    thread_id TEXT PRIMARY KEY, run_id TEXT, ticket_id TEXT, created_at TEXT, reasons TEXT,
    proposal TEXT, status TEXT, decided_at TEXT, reviewer TEXT, note TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AutomationCatalog:
    def __init__(self, path: Path):
        self.items: dict[str, dict[str, Any]] = {a["id"]: a for a in yaml.safe_load(path.read_text())["automations"]}

    def for_category(self, category: str | None) -> list[dict[str, Any]]:
        return [a for a in self.items.values() if not category or category in a["categories"]]

    def get(self, automation_id: str | None) -> dict[str, Any] | None:
        return self.items.get(automation_id or "")


class ITSM:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def _exec(self, sql: str, params: tuple[Any, ...]) -> None:
        with self._lock:
            self._conn.execute(sql, params)
            self._conn.commit()

    # ------------------------------------------------------------------ tool endpoints
    def upsert_ticket(self, ticket: dict[str, Any], *, route: str, status: str, queue: str, priority: str,
                      category: str, subcategory: str, confidence: float, run_id: str) -> None:
        self._exec(
            "INSERT INTO tickets (ticket_id, store_id, subject, category, subcategory, priority, status, route,"
            " assigned_queue, confidence, last_run_id, updated_at, payload) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(ticket_id) DO UPDATE SET category=excluded.category, subcategory=excluded.subcategory,"
            " priority=excluded.priority, status=excluded.status, route=excluded.route,"
            " assigned_queue=excluded.assigned_queue, confidence=excluded.confidence,"
            " last_run_id=excluded.last_run_id, updated_at=excluded.updated_at",
            (ticket["ticket_id"], ticket.get("store_id"), ticket.get("subject"), category, subcategory, priority,
             status, route, queue, confidence, run_id, _now(), json.dumps(ticket, default=str)),
        )

    def add_comment(self, ticket_id: str, body: str, *, visibility: str = "internal",
                    author: str = "ResolveIQ agent") -> None:
        self._exec("INSERT INTO comments (ticket_id, ts, author, visibility, body) VALUES (?,?,?,?,?)",
                   (ticket_id, _now(), author, visibility, body))

    def notify(self, ticket_id: str, recipient: str, subject: str, body: str) -> None:
        self._exec("INSERT INTO notifications (ts, ticket_id, recipient, subject, body) VALUES (?,?,?,?,?)",
                   (_now(), ticket_id, recipient, subject, body))

    def run_automation(self, ticket_id: str, automation: dict[str, Any], approved_by: str) -> dict[str, Any]:
        result = {"automation_id": automation["id"], "status": "success (simulated)",
                  "result": automation.get("simulated_result", "done")}
        self._exec("INSERT INTO automation_runs (ts, ticket_id, automation_id, approved_by, status, result)"
                   " VALUES (?,?,?,?,?,?)", (_now(), ticket_id, automation["id"], approved_by,
                                             result["status"], result["result"]))
        return result

    # ------------------------------------------------------------------ approvals queue
    def request_approval(self, thread_id: str, run_id: str, ticket_id: str, reasons: list[str],
                         proposal: dict[str, Any]) -> None:
        self._exec("INSERT OR REPLACE INTO approvals (thread_id, run_id, ticket_id, created_at, reasons, proposal,"
                   " status) VALUES (?,?,?,?,?,?,?)", (thread_id, run_id, ticket_id, _now(), json.dumps(reasons),
                                                       json.dumps(proposal, default=str), "pending"))

    def decide_approval(self, thread_id: str, approved: bool, reviewer: str, note: str) -> None:
        self._exec("UPDATE approvals SET status=?, decided_at=?, reviewer=?, note=? WHERE thread_id=?",
                   ("approved" if approved else "rejected", _now(), reviewer, note, thread_id))

    # ------------------------------------------------------------------ reads
    def df(self, table: str, ticket_id: str | None = None, limit: int = 200) -> pd.DataFrame:
        if table not in {"tickets", "comments", "notifications", "automation_runs", "approvals"}:
            raise ValueError(table)
        order = "updated_at" if table == "tickets" else ("created_at" if table == "approvals" else "id")
        if ticket_id:
            return pd.read_sql_query(f"SELECT * FROM {table} WHERE ticket_id=? ORDER BY {order} DESC",
                                     self._conn, params=(ticket_id,))
        return pd.read_sql_query(f"SELECT * FROM {table} ORDER BY {order} DESC LIMIT ?", self._conn, params=(limit,))

    def pending_approvals(self) -> list[dict[str, Any]]:
        cur = self._conn.execute("SELECT * FROM approvals WHERE status='pending' ORDER BY created_at")
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]
