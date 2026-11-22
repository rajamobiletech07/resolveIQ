"""Structured-data access ("semantic layer") of the simulated phData Intelligence Platform.

DuckDB SQL over the dataset's CSV/JSON files stands in for Snowflake tables. Agents never
query raw files: they call these typed tools, so every fact (store, asset, SLA, known bug,
history) is deterministic and auditable.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from resolveiq.schemas import KnownBug, Ticket

# Which asset types are plausible for each category (soft check only; the dataset is noisy).
EXPECTED_ASSET_TYPES: dict[str, set[str]] = {
    "POS": {"POS Terminal", "Receipt Printer"},
    "Printers": {"Receipt Printer", "POS Terminal"},
    "Wi-Fi / Network": {"Network Router", "POS Terminal", "Self-Order Kiosk"},
    "Soft Serve": {"Soft Serve Machine"},
    "Kiosks": {"Self-Order Kiosk"},
}
_WORD = re.compile(r"[a-z0-9]{3,}")


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall((text or "").lower()))


class DataService:
    def __init__(self, dataset_dir: Path):
        self.root = Path(dataset_dir)
        if not (self.root / "data").exists():
            raise FileNotFoundError(f"Dataset not found at {self.root}. Check paths.dataset_dir in settings.yaml")
        self.con = duckdb.connect(database=":memory:")
        for table, file in (("stores", "data/stores.csv"), ("assets", "data/assets.csv"),
                            ("sla", "data/sla_matrix.csv"), ("version_matrix", "kb/system-specs/version-matrix.csv")):
            df = pd.read_csv(self.root / file, dtype=str, keep_default_na=False)
            self.con.register(f"{table}_df", df)
            self.con.execute(f"CREATE TABLE {table} AS SELECT * FROM {table}_df")
        self.tickets: dict[str, dict[str, Any]] = self._load_tickets()
        flat = pd.DataFrame([{
            "ticket_id": t["ticket_id"], "store_id": t.get("store_id"), "category": t.get("category"),
            "subcategory": t.get("subcategory"), "priority": t.get("priority"), "status": t.get("status"),
            "subject": t.get("subject"), "date_opened": t.get("date_opened"),
            "has_resolution": bool(t.get("resolution_notes")),
        } for t in self.tickets.values()])
        self.con.register("tickets_df", flat)
        self.con.execute("CREATE TABLE tickets AS SELECT * FROM tickets_df")
        self._ticket_tokens = {tid: _tokens(f"{t.get('subject')} {t.get('description')}") for tid, t in self.tickets.items()}

    # ------------------------------------------------------------------ loading
    def _load_tickets(self) -> dict[str, dict[str, Any]]:
        tickets: dict[str, dict[str, Any]] = {}
        for path in sorted((self.root / "tickets").rglob("INC-*.json")):
            try:
                data = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            tickets.setdefault(data["ticket_id"], data)
        return tickets

    def resolve_index_path(self, filename: str) -> Path | None:
        """train_index.csv lists 'raw/INC-x.json' but files live in tickets/train/. Try both."""
        candidates = [self.root / "tickets" / filename, self.root / "tickets" / "train" / Path(filename).name]
        candidates += list((self.root / "tickets").rglob(Path(filename).name))
        return next((p for p in candidates if p.exists()), None)

    def train_index(self) -> list[dict[str, str]]:
        with open(self.root / "tickets" / "train_index.csv") as f:
            return list(csv.DictReader(f))

    def labels(self) -> dict[str, dict[str, Any]]:
        path = self.root / "labels" / "train_labels.json"
        return {row["ticket_id"]: row for row in json.loads(path.read_text())} if path.exists() else {}

    # ------------------------------------------------------------------ lookups (tools)
    def query(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        cur = self.con.execute(sql, params or [])
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        return self.tickets.get(ticket_id)

    def get_store(self, store_id: str | None) -> dict[str, Any] | None:
        if not store_id:
            return None
        rows = self.query("SELECT * FROM stores WHERE store_id = ?", [store_id])
        return rows[0] if rows else None

    def get_asset(self, asset_id: str | None) -> dict[str, Any] | None:
        if not asset_id:
            return None
        rows = self.query("SELECT * FROM assets WHERE asset_id = ?", [asset_id])
        return rows[0] if rows else None

    def assets_for_store(self, store_id: str) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM assets WHERE store_id = ? ORDER BY asset_id", [store_id])

    def known_systems(self) -> set[str]:
        return {r["system"] for r in self.query("SELECT DISTINCT system FROM version_matrix")}

    def known_bug(self, system_version: str | None) -> tuple[bool, KnownBug | None]:
        """Returns (system_is_known, matching version-matrix row)."""
        if not system_version:
            return False, None
        rows = self.query("SELECT * FROM version_matrix WHERE (system || ' ' || version) = ?", [system_version.strip()])
        if rows:
            r = rows[0]
            return True, KnownBug(system=r["system"], version=r["version"], known_bugs=r["known_bugs"],
                                  patch_available=r["patch_available"], notes=r.get("notes") or None)
        known = any(system_version.startswith(s) for s in self.known_systems())
        return known, None

    def sla(self, priority: str, category: str | None) -> dict[str, Any]:
        rows = self.query("SELECT * FROM sla WHERE priority = ? AND category = ?", [priority, category or ""])
        if not rows:
            rows = self.query("SELECT * FROM sla WHERE priority = ? AND category = 'General'", [priority])
        return {k: (int(v) if k.endswith("minutes") else v) for k, v in rows[0].items()} if rows else {}

    def recurring_count(self, ticket: Ticket, days: int = 30) -> int:
        opened = ticket.opened_at()
        if not (opened and ticket.store_id and ticket.category):
            return 0
        count = 0
        for t in self.tickets.values():
            if t["ticket_id"] == ticket.ticket_id or t.get("store_id") != ticket.store_id:
                continue
            if t.get("category") != ticket.category:
                continue
            try:
                d = datetime.fromisoformat(t["date_opened"])
            except (KeyError, ValueError, TypeError):
                continue
            if opened - timedelta(days=days) <= d <= opened:
                count += 1
        return count

    def related(self, ticket_ids: list[str]) -> list[dict[str, Any]]:
        out = []
        for tid in ticket_ids or []:
            t = self.tickets.get(tid)
            out.append({"ticket_id": tid, "found": bool(t), "subject": t.get("subject") if t else None,
                        "status": t.get("status") if t else None,
                        "resolution_notes": t.get("resolution_notes") if t else None})
        return out

    def similar_resolved(self, ticket: Ticket, category: str | None, k: int = 3) -> list[dict[str, Any]]:
        """Past resolved/closed tickets with resolution notes (never the ticket being triaged)."""
        query_tokens = _tokens(ticket.text)
        scored = []
        for tid, t in self.tickets.items():
            if tid == ticket.ticket_id or not t.get("resolution_notes"):
                continue
            if t.get("status") not in ("Resolved", "Closed"):
                continue
            sim = len(query_tokens & self._ticket_tokens[tid]) / max(len(query_tokens | self._ticket_tokens[tid]), 1)
            if category and t.get("category") == category:
                sim += 0.05
            scored.append((sim, t))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"ticket_id": t["ticket_id"], "similarity": round(s, 3), "subject": t["subject"],
                 "resolution_notes": t["resolution_notes"]} for s, t in scored[:k] if s > 0.08]
