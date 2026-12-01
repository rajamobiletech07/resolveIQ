"""Run the offline evaluation.

    uv run python evals/run_eval.py --split all --judge                  # all 220 labeled tickets, every category
    uv run python evals/run_eval.py --split chaos --judge                # the 36 chaos tickets
    uv run python evals/run_eval.py --split all --category "Soft Serve"  # one category
    uv run python evals/run_eval.py --split dev --limit 10 --provider mock
    uv run python evals/run_eval.py --split all --no-ragas               # skip the RAGAS metrics (cheaper)
    uv run python evals/run_eval.py --split all --judge --model gpt-5.4-nano   # one cheap model for everything

Metrics: agent (routing, escalation, task completion, package completeness, chaos), retrieval, RAGAS (faithfulness,
answer relevancy, context precision/recall, answer correctness) and the LLM judge, against evals.targets.
With Langfuse configured every run is an experiment on the dataset evals.langfuse_dataset.
Reports are written to runtime/eval/reports/<timestamp>_<split>_<provider>/ (results.csv, metrics.json, report.md).
"""
from __future__ import annotations

import argparse
import sys

from resolveiq.config import load_settings
from resolveiq.evaluation import SPLITS, evaluate
from resolveiq.schemas import CATEGORIES


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev", choices=SPLITS)
    p.add_argument("--category", choices=[c for c in CATEGORIES if c != "Unknown"],
                   help="only tickets of this category (dataset category)")
    p.add_argument("--limit", type=int)
    p.add_argument("--resume", action="store_true",
                   help="reuse successful rows of the latest report for this split and run only missing/failed tickets")
    p.add_argument("--judge", action="store_true", help="LLM-as-judge on resolution quality (uses the reasoning model)")
    p.add_argument("--model", help="one model for every eval call: agent, judge and RAGAS (e.g. gpt-5.4-nano)")
    p.add_argument("--no-ragas", action="store_true", help="skip the RAGAS metrics (default: evals.ragas.enabled)")
    p.add_argument("--provider", choices=["openai", "groq", "mock"],
                   help="default: evals.provider + evals.models in settings.yaml (OpenAI gpt-5.4-mini / -nano, no fallback)")
    a = p.parse_args()
    settings = load_settings()

    def progress(i: int, n: int, tid: str) -> None:
        print(f"\r[{i}/{n}] {tid}", end="", file=sys.stderr, flush=True)

    _, metrics, report_dir = evaluate(settings, split=a.split, limit=a.limit, judge=a.judge, progress=progress,
                                      provider=a.provider, resume=a.resume, category=a.category,
                                      ragas=False if a.no_ragas else None, model=a.model)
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
