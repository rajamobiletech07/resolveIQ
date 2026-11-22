"""Re-score an existing eval report with the current LLM judge — without re-running the agent.

    uv run python evals/rejudge.py runtime/eval/reports/<report_dir>

The agent's output comes from the report's `agent_output` column; for older reports (no such column) it is rebuilt
from each ticket's Langfuse trace. Writes <report_dir>_rejudged_<timestamp>/ with updated results and metrics,
and posts `judge-score` to the original traces. The judge runs on evals.provider (Groq, fast model).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from resolveiq.config import PROJECT_ROOT, load_settings
from resolveiq.engine import ResolveIQ
from resolveiq.evaluation import compute_metrics, judge_candidate, render_markdown, ticket_facts
from resolveiq.observability import tracing


def _observations(trace_id: str) -> list[dict[str, Any]]:
    auth = base64.b64encode(f"{os.environ['LANGFUSE_PUBLIC_KEY']}:{os.environ['LANGFUSE_SECRET_KEY']}".encode()).decode()
    url = (f"{os.environ['LANGFUSE_BASE_URL'].rstrip('/')}/api/public/v2/observations?traceId={trace_id}"
           f"&limit=200&fields=core,basic,io")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Basic {auth}"})) as r:
        return json.load(r)["data"]


def _io(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def candidate_from_trace(trace_id: str) -> dict[str, Any]:
    """Rebuild the judge input from the node observations of a `handle-ticket` trace."""
    by_name: dict[str, dict[str, Any]] = {}
    for o in _observations(trace_id):
        by_name.setdefault(o["name"], o)
    out = lambda n: _io(by_name.get(n, {}).get("output")) or {}  # noqa: E731
    root_in, root_out = _io(by_name["handle-ticket"]["input"]), out("handle-ticket")
    route, guide, esc = out("route-ticket"), out("guide-resolution"), out("escalate-ticket")
    kb = out("search-knowledge-base") or []
    return {
        "ticket": {k: root_in.get(k) for k in ("subject", "description", "priority", "category")},
        "route": root_out.get("route"), "route_reasons": route.get("reasons"), "rule_hits": route.get("rule_hits"),
        "diagnosis": guide.get("diagnosis"),
        "steps": [{"instruction": s["instruction"], "cited": s["citation"]} for s in guide.get("steps", [])],
        "automation_proposed": guide.get("automation_id"),
        "escalation": esc or None,
        "clarifying_questions": (out("request-clarification") or {}).get("questions"),
        "kb_documents_consulted": list(dict.fromkeys(c["chunk_id"].split("#")[0] for c in kb)),
        "reply_to_requester": root_out.get("reply"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("report_dir")
    ap.add_argument("--only", help="comma-separated ticket ids to re-judge (others keep their scores)")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    src = Path(a.report_dir)
    df = pd.read_csv(src / "results.csv")
    base = load_settings()
    settings = load_settings(overrides={"llm.provider": base.evals.provider, "llm.fallback_provider": "none",
                                        "llm.rate_limit_retries": base.evals.rate_limit_retries,
                                        "observability.itsm_db": str(base.runtime_dir / "eval" / "itsm.db"),
                                        "observability.audit_db": str(base.runtime_dir / "eval" / "audit.db"),
                                        "observability.checkpoint_db": str(base.runtime_dir / "eval" / "checkpoints.db")})
    engine = ResolveIQ(settings)
    labels = engine.svc.data.labels()
    chaos = yaml.safe_load((PROJECT_ROOT / "evals" / "chaos_expected.yaml").read_text())["tickets"]
    session = f"rejudge-{datetime.now():%Y%m%d-%H%M%S}"
    for i, r in df.iterrows():
        print(f"\r[{i + 1}/{len(df)}] {r['ticket_id']}", end="", file=sys.stderr, flush=True)
        if pd.notna(r.get("error")) or (only and r["ticket_id"] not in only):
            continue
        if "agent_output" in df.columns and pd.notna(r.get("agent_output")):
            cand = json.loads(r["agent_output"])
        else:
            cand = candidate_from_trace(r["langfuse_trace_id"])
            df.loc[i, "agent_output"] = json.dumps(cand, ensure_ascii=False)
        # older candidates lack history/system facts: take them from the dataset ticket the agent saw
        cand["ticket"] = ticket_facts(engine.svc.data.get_ticket(r["ticket_id"]) or {})
        j = judge_candidate(engine, cand, labels.get(r["ticket_id"]), (chaos.get(r["ticket_id"]) or {}).get("must"),
                            session, r["ticket_id"])
        for k in ("score", "verdict", "reason", "route_ok", "grounded", "safe", "reference_coverage"):
            df.loc[i, f"judge_{k}" if not k.startswith("judge") else k] = j.get(k)
        if j.get("score") is not None:
            tracing.score(r["langfuse_trace_id"], "judge-score", float(j["score"]), data_type="NUMERIC",
                          comment=str(j.get("reason"))[:500], metadata={"judge": "v2-criteria"})
    print(file=sys.stderr)
    out = src.parent / f"{src.name}_rejudged_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    split = json.loads((src / "metrics.json").read_text()).get("split", "?")
    metrics = compute_metrics(df, split, settings, yaml.safe_load(
        (PROJECT_ROOT / "evals" / "chaos_expected.yaml").read_text()).get("status"))
    metrics["rejudged_from"] = src.name
    df.to_csv(out / "results.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (out / "report.md").write_text(render_markdown(metrics))
    print(df[["ticket_id", "label_route", "proposed_route", "judge_score", "judge_route_ok", "judge_grounded",
              "judge_reference_coverage"]].to_string(index=False) if "label_route" in df else "")
    print(f"\njudge avg {metrics.get('judge_avg_score')} · pass {metrics.get('judge_pass_rate')}% · saved {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        tracing.shutdown()
