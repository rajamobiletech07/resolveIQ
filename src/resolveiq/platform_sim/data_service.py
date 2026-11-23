"""Structured-data access ("semantic layer") of the simulated phData Intelligence Platform.

DuckDB SQL over the dataset's CSV/JSON files stands in for Snowflake tables. Agents never
query raw files: they call these typed tools, so every fact (store, asset, SLA, known bug,
history) is deterministic and auditable.

Storage: `main.py ingest` builds `paths.platform_db` (runtime/platform.duckdb) from the dataset; the app opens it
READ-ONLY, so DBeaver / the duckdb CLI can open the same file read-only at the same time (see docs/DATA.md).
Without a path (tests) the tables live in memory.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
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


# Structured source files -> DuckDB tables (all columns as text, like the raw CSVs).
CSV_TABLES = (("stores", "data/stores.csv"), ("assets", "data/assets.csv"), ("sla", "data/sla_matrix.csv"),
              ("version_matrix", "kb/system-specs/version-matrix.csv"), ("train_index", "tickets/train_index.csv"))
# Ticket fields copied to the `tickets` table. Contact fields (submitted_by, contact_phone) are left out on purpose.
TICKET_COLUMNS = ("ticket_id", "store_id", "store_name", "date_opened", "priority", "category", "subcategory", "status",
                  "subject", "description", "asset_id", "system_version", "escalation_flag", "resolution_notes")


class DataService:
    def __init__(self, dataset_dir: Path, db_path: Path | None = None):
        self.root = Path(dataset_dir)
        if not (self.root / "data").exists():
            raise FileNotFoundError(f"Dataset not found at {self.root}. Check paths.dataset_dir in settings.yaml")
        self.db_path = Path(db_path) if db_path else None
        self.tickets: dict[str, dict[str, Any]] = self._load_tickets()
        if self.db_path is None:
            self.con = duckdb.connect(database=":memory:")
            self._create_tables(self.con)
        else:
            if not self.is_current():
                self.build()
            self.con = duckdb.connect(str(self.db_path), read_only=True)
        self._ticket_tokens = {tid: _tokens(f"{t.get('subject')} {t.get('description')}") for tid, t in self.tickets.items()}

    # ------------------------------------------------------------------ ingest (DuckDB file)
    def source_files(self) -> list[Path]:
        files = [self.root / f for _, f in CSV_TABLES] + [self.root / "labels" / "train_labels.json"]
        return files + sorted((self.root / "tickets").rglob("INC-*.json"))

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for f in self.source_files():
            if f.exists():
                h.update(f.relative_to(self.root).as_posix().encode())
                h.update(f.read_bytes())
        return h.hexdigest()[:16]

    def is_current(self) -> bool:
        if self.db_path is None or not self.db_path.exists():
            return False
        try:
            with duckdb.connect(str(self.db_path), read_only=True) as con:
                row = con.execute("SELECT value FROM _meta WHERE key = 'fingerprint'").fetchone()
        except duckdb.Error:
            return False
        return bool(row) and row[0] == self.fingerprint()

    def build(self) -> dict[str, Any]:
        """(Re)build the DuckDB file from the dataset. Writes a temp file and swaps it in, so a running app keeps
        reading its open copy until it restarts."""
        if self.db_path is None:
            return {"status": "in_memory"}
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.db_path.with_suffix(".building.duckdb")
        tmp.unlink(missing_ok=True)
        with duckdb.connect(str(tmp)) as con:
            counts = self._create_tables(con)
            con.execute("CREATE TABLE _meta (key VARCHAR, value VARCHAR)")
            con.execute("INSERT INTO _meta VALUES ('fingerprint', ?), ('built_at', ?), ('dataset_dir', ?)",
                        [self.fingerprint(), datetime.now().isoformat(timespec="seconds"), str(self.root)])
        os.replace(tmp, self.db_path)
        return {"status": "built", "path": str(self.db_path), "tables": counts}

    def _create_tables(self, con: duckdb.DuckDBPyConnection) -> dict[str, int]:
        frames: dict[str, pd.DataFrame] = {}
        for table, file in CSV_TABLES:
            frames[table] = pd.read_csv(self.root / file, dtype=str, keep_default_na=False)
        frames["tickets"] = pd.DataFrame([{
            **{c: (json.dumps(t.get(c)) if isinstance(t.get(c), (list, dict)) else t.get(c)) for c in TICKET_COLUMNS},
            "tags": ", ".join(t.get("tags") or []), "related_tickets": ", ".join(t.get("related_tickets") or []),
            "history_entries": len(t.get("ticket_history") or []),
            "has_resolution": bool(t.get("resolution_notes")),
        } for t in self.tickets.values()])
        labels = list(self.labels().values())
        frames["labels"] = pd.DataFrame([{
            **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items() if k != "relevant_kb_docs"},
            "relevant_kb_docs": ", ".join(r.get("relevant_kb_docs") or []),
        } for r in labels]) if labels else pd.DataFrame()
        counts = {}
        for table, df in frames.items():
            if df.empty:
                continue
            con.register("_src", df)
            con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM _src")
            con.unregister("_src")
            counts[table] = len(df)
        return counts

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

    def train_index(self) -> list[dict[str, str]]:
        with open(self.root / "tickets" / "train_index.csv") as f:
            return list(csv.DictReader(f))

    def labels(self) -> dict[str, dict[str, Any]]:
        path = self.root / "labels" / "train_labels.json"
        return {row["ticket_id"]: row for row in json.loads(path.read_text())} if path.exists() else {}

    # ------------------------------------------------------------------ lookups (tools)
    def query(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        cur = self.con.cursor().execute(sql, params or [])   # cursor per call: safe across API threads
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
