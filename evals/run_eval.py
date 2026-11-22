"""Run the offline evaluation.

    uv run python evals/run_eval.py --split dev --limit 30
    uv run python evals/run_eval.py --split holdout --judge
    uv run python evals/run_eval.py --split chaos --provider mock

Reports are written to runtime/eval/reports/<timestamp>_<split>_<provider>/ (results.csv, metrics.json, report.md).
"""
from __future__ import annotations

import argparse
import sys

from resolveiq.config import load_settings
from resolveiq.evaluation import evaluate


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev", choices=["dev", "holdout", "all", "pilot", "chaos"])
    p.add_argument("--limit", type=int)
    p.add_argument("--resume", action="store_true",
                   help="reuse successful rows of the latest report for this split and run only missing/failed tickets")
    p.add_argument("--judge", action="store_true", help="LLM-as-judge on resolution quality (uses the fast model)")
    p.add_argument("--provider", choices=["openai", "groq", "mock"],
                   help="default: evals.provider in settings.yaml (groq, no fallback)")
    a = p.parse_args()
    settings = load_settings()

    def progress(i: int, n: int, tid: str) -> None:
        print(f"\r[{i}/{n}] {tid}", end="", file=sys.stderr, flush=True)

    _, metrics, report_dir = evaluate(settings, split=a.split, limit=a.limit, judge=a.judge, progress=progress,
                                      provider=a.provider, resume=a.resume)
    print(file=sys.stderr)
    print((report_dir / "report.md").read_text())
    print(f"\nReport folder: {report_dir}")
    return 0


if __name__ == "__main__":
    from resolveiq.observability import tracing

    try:
        raise SystemExit(main())
    finally:
        tracing.shutdown()  # flush queued Langfuse spans before the process exits
