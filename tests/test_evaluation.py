"""Eval harness: per-ticket rows, agent KPIs, RAGAS inputs and KPI targets (mock provider, no network)."""
from __future__ import annotations

import asyncio

import pandas as pd
import yaml

from resolveiq.config import PROJECT_ROOT
from resolveiq.evaluation import (ESCALATION_MANDATORY_FIELDS, KPI_ORDER, _Runner, compute_metrics, row_scores, select,
                                  task_completed)
from resolveiq.rag_eval import agent_answer, grounding_contexts, kb_contexts


def _runner(engine, n):
    chaos = yaml.safe_load((PROJECT_ROOT / "evals" / "chaos_expected.yaml").read_text())
    return _Runner(engine, split="dev", judge=False, scorer=None, chaos_cfg=chaos, session="test", environment="test",
                   stop_after=3, progress=None, total=n)


def test_runner_rows_and_scores(engine, settings):
    ids = [i for i, _ in select(engine, "dev", limit=4)]
    r = _runner(engine, len(ids))

    async def go():
        for tid in ids:
            out = await r.task(item={"input": {"ticket_id": tid}})
            assert out and "error" not in out
            evals = await r.evaluate_item(input={"ticket_id": tid})
            names = {e.name for e in evals}
            assert {"route-correct", "task-completed", "doc-hit", "latency-s"} <= names

    asyncio.run(go())
    df = pd.DataFrame([r.rows[i] for i in ids])
    assert df["error"].isna().all()
    m = compute_metrics(df, "dev", settings, "DRAFT", {"routing_accuracy": 85, "task_completion_rate": 85})
    assert "task_completion_rate" in m and "routing_accuracy" in m
    assert m["kpis"]["routing_accuracy"]["target"] == 85
    assert m["kpis"]["routing_accuracy"]["met"] == (m["routing_accuracy"] >= 85)
    assert list(m["kpis"]) == [k for k in KPI_ORDER if k in m["kpis"]]
    assert set(m["by_category"]) <= set(df["category"])


def test_task_completed_rules():
    label_guide = {"correct_routing": "l1_guided", "expected_agent_action": "retrieve_runbook_and_guide"}
    guided = {"proposed_route": "l1_guided", "guidance": {"steps": [{"step": 1}]}}
    assert task_completed(guided, label_guide, doc_hit=True)
    assert not task_completed(guided, label_guide, doc_hit=False)            # guidance without the right runbook
    assert not task_completed({"proposed_route": "l2_escalation", "escalation": {}}, label_guide, True)  # wrong route
    label_esc = {"correct_routing": "l2_escalation", "expected_agent_action": "escalate_l2"}
    esc = {"proposed_route": "l2_escalation", "escalation": {"executive_summary": "x"}}
    assert task_completed(esc, label_esc, doc_hit=False)
    assert not task_completed(esc, label_esc | {"expected_agent_action": "retrieve_runbook_and_guide"}, False)
    assert ESCALATION_MANDATORY_FIELDS == 4


def test_ragas_inputs_from_state():
    state = {
        "ticket": {"subject": "Printer offline", "description": "Receipt printer shows E04", "ticket_history": []},
        "retrieved": [{"doc_path": "runbooks/printer-offline.md", "section": "Steps", "text": "Power cycle the printer."}],
        "guidance": {"diagnosis": "Printer lost USB link", "verification": "Print a test receipt",
                     "steps": [{"step": 1, "instruction": "Power cycle the printer"}]},
        "enrichment": {"asset": {"asset_id": "PRN-1"}},
    }
    answer = agent_answer(state)
    assert "Likely cause: Printer lost USB link" in answer and "1. Power cycle the printer" in answer
    assert kb_contexts(state) == ["[runbooks/printer-offline.md · Steps]\nPower cycle the printer."]
    ctx = grounding_contexts(state)
    assert any("none recorded" in c for c in ctx)          # an empty history is a fact the agent may state
    assert any("PRN-1" in c for c in ctx)                   # tool facts count as grounding for faithfulness
    esc = agent_answer({"escalation": {"executive_summary": "POS down", "recommended_l2_actions": ["Check logs"]}})
    assert "Summary: POS down" in esc and "Recommended L2 actions: Check logs" in esc


def test_row_scores_types():
    row = {"route_correct": True, "faithfulness": 0.5, "judge_score": 4, "judge_reason": "ok", "mrr": float("nan")}
    scores = {n: (v, d) for n, v, d, _ in row_scores(row)}
    assert scores["route-correct"] == (1, "BOOLEAN")
    assert scores["faithfulness"] == (0.5, "NUMERIC")
    assert "mrr" not in scores                               # NaN metrics are not sent
