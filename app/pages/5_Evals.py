"""Run and browse offline evaluations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from common import engine, page  # noqa: E402
from resolveiq.config import load_settings  # noqa: E402
from resolveiq.evaluation import TARGETS, evaluate  # noqa: E402

page("Evals", "📊")
st.title("📊 Evaluation")
st.caption("Scores the agent's proposed route (before any human decision) against the provided labels. Eval runs "
           "write to separate databases under runtime/eval/ so they don't pollute the demo ITSM.")
eng = engine()

with st.form("eval"):
    c = st.columns(4)
    split = c[0].selectbox("Split", ["pilot", "dev", "holdout", "all", "chaos"])
    limit = c[1].number_input("Limit (0 = all)", 0, 256, 20)
    judge = c[2].checkbox("LLM-as-judge", help="Scores resolution quality vs the reference (uses the fast model)")
    ev_default = eng.settings.evals.provider
    ev_provider = c[3].selectbox("Eval provider", ["groq", "mock", "openai"],
                                 index=["groq", "mock", "openai"].index(ev_default) if ev_default in ("groq", "mock", "openai") else 0,
                                 help="Evals default to the free tier (Groq, no fallback); openai spends credits")
    go = st.form_submit_button("Run evaluation", type="primary")
if go:
    bar = st.progress(0.0, "starting…")
    df, metrics, report = evaluate(load_settings(), split=split, limit=limit or None, judge=judge, provider=ev_provider,
                                   progress=lambda i, n, t: bar.progress(i / n, f"{i}/{n} {t}"))
    bar.empty()
    st.success(f"Saved to {report}")

reports_dir = eng.settings.runtime_dir / "eval" / "reports"
reports = sorted(reports_dir.glob("*/metrics.json"), reverse=True) if reports_dir.exists() else []
if not reports:
    st.info("No evaluation reports yet.")
    st.stop()
sel = st.selectbox("Report", reports, format_func=lambda p: p.parent.name)
m = json.loads(sel.read_text())
if m.get("provider") == "mock":
    st.warning("Provider was **mock** (offline heuristics): numbers prove the pipeline works, not answer quality.")
if m.get("chaos_expectations_status") == "DRAFT":
    st.info("Chaos expectations are a DRAFT pending review (evals/chaos_expected.yaml).")
keys = [k for k in ("routing_accuracy", "routing_macro_f1", "escalation_recall", "escalation_precision",
                    "retrieval_doc_hit_at_k", "retrieval_mrr", "grounded_step_rate", "chaos_pass_rate",
                    "judge_avg_score", "latency_p50_s", "fallback_rate", "guardrail_trigger_rate") if m.get(k) is not None]
cols = st.columns(4)
for i, k in enumerate(keys):
    tgt = TARGETS.get(k)
    delta = None if tgt is None else f"{m[k] - tgt:+.1f} vs target {tgt}"
    cols[i % 4].metric(k.replace("_", " "), m[k], delta)
if m.get("confusion"):
    st.subheader("Confusion (label → proposed)")
    st.dataframe(pd.Series(m["confusion"]).rename("count").to_frame(), use_container_width=True)
if m.get("chaos_by_type"):
    st.subheader("Chaos pass rate by type")
    st.bar_chart(pd.Series(m["chaos_by_type"]))
st.subheader("Per-ticket results")
st.dataframe(pd.read_csv(sel.parent / "results.csv"), hide_index=True, use_container_width=True)
