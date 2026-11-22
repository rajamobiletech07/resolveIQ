#!/usr/bin/env bash
# Daily evaluation plan on the Groq free tier (evals.provider in settings.yaml; no OpenAI spend):
#   1. pilot   — 34 labeled printer tickets, with LLM-as-judge (gpt-oss-20b)
#   2. chaos   — 36 unlabeled chaos tickets vs evals/chaos_expected.yaml
#   3. holdout — 20-ticket stratified sample of the hold-out split
# Groq's free tier allows 200K tokens/day on gpt-oss-120b (~30-40 tickets). Every step uses --resume, so running
# this script again (e.g. the next day) continues where the quota stopped it. Rate limits are waited out.
# Reports: runtime/eval/reports/
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=runtime/eval/plan_$(date +%Y%m%d-%H%M%S).log
mkdir -p runtime/eval
run() { echo "=== $* ($(date +%H:%M:%S))" | tee -a "$LOG"; uv run python evals/run_eval.py "$@" 2>>"$LOG.progress" | tee -a "$LOG"; }
run --split pilot --judge --resume
run --split chaos --resume
run --split holdout --limit 20 --resume
echo "=== done ($(date +%H:%M:%S)) — log: $LOG" | tee -a "$LOG"
