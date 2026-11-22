"""Run a folder (or list) of unseen ticket JSON files through the agent — e.g. the panel's test cases.

    uv run python scripts/run_batch.py path/to/test_tickets/ --out runtime/batch_results.csv
    uv run python scripts/run_batch.py ticket1.json ticket2.json

Accepts one ticket per file, or a JSON array of tickets in a file. Human approvals are auto-rejected
(--approve no, the safe default) unless you pass --approve yes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from resolveiq.config import load_settings
from resolveiq.engine import ResolveIQ


def load_tickets(paths: list[str]) -> list[dict]:
    tickets: list[dict] = []
    for p in paths:
        path = Path(p)
        files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
        for f in files:
            data = json.loads(f.read_text())
            tickets.extend(data if isinstance(data, list) else [data])
    return tickets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="runtime/batch_results.csv")
    ap.add_argument("--provider", choices=["openai", "groq", "mock"])
    ap.add_argument("--approve", choices=["yes", "no"], default="no")
    a = ap.parse_args()
    engine = ResolveIQ(load_settings(overrides={"llm.provider": a.provider} if a.provider else None))
    tickets = load_tickets([p for p in a.paths if p])
    rows = []
    for i, t in enumerate(tickets, 1):
        print(f"\r[{i}/{len(tickets)}] {t.get('ticket_id')}", end="", file=sys.stderr, flush=True)
        out = engine.run(t, source="batch", hitl_mode="auto_approve" if a.approve == "yes" else "auto_reject")
        s = out.state
        rows.append({"ticket_id": (s.get("ticket") or {}).get("ticket_id"), "route": s.get("route"),
                     "proposed_route": s.get("proposed_route"), "confidence": s.get("confidence"),
                     "priority": (s.get("escalation") or {}).get("priority") or (s.get("enrichment") or {}).get("priority_final"),
                     "category": (s.get("triage") or {}).get("category"), "status": s.get("status"),
                     "rule_hits": ",".join((s.get("routing") or {}).get("rule_hits", [])),
                     "guardrails_failed": ",".join(g["name"] for g in s.get("guardrails", []) if not g.get("passed")),
                     "kb_docs": ",".join(dict.fromkeys(c["doc_path"] for c in s.get("retrieved", []))),
                     "requester_message": s.get("requester_message"), "thread_id": out.thread_id})
    print(file=sys.stderr)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df[["ticket_id", "route", "confidence", "priority", "category", "rule_hits"]].to_string(index=False))
    print(f"\nSaved {len(df)} results to {a.out}")
    return 0


if __name__ == "__main__":
    from resolveiq.observability import tracing

    try:
        raise SystemExit(main())
    finally:
        tracing.shutdown()  # flush queued Langfuse spans before the process exits
