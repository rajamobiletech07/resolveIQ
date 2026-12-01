"""Offline evaluation harness against the provided labels (and the draft chaos expectations).

Splits (deterministic, stratified by label):
  dev      ~70% of the 220 labeled tickets — tune prompts/thresholds here only
  holdout  ~30% — report final numbers here
  all      all 220 labeled tickets
  chaos    the 36 unlabeled chaos tickets, scored against evals/chaos_expected.yaml
category (optional) restricts any split to one category, e.g. "Soft Serve"; metrics always include a per-category
breakdown (metrics["by_category"]).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import statistics
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import yaml

from resolveiq.config import PROJECT_ROOT, Settings, load_settings
from resolveiq.engine import ResolveIQ
from resolveiq.llm.provider import LLMUnavailable
from resolveiq.observability import tracing
from resolveiq.rag_eval import RAG_METRICS, RagasScorer  # RagasScorer imports ragas only when built
from resolveiq.rules.sop_rules import missing_escalation_fields
from resolveiq.schemas import JudgeScore, judge_score

log = logging.getLogger(__name__)
LANGFUSE_EXPERIMENT_ENV = "sdk-experiment"   # environment Langfuse gives experiment traces

JUDGE_SYSTEM = """You evaluate one run of an L1 IT-support agent for restaurant stores against a reference answer.
Judge ONLY what can be verified from <agent_output>; return the four criteria and a short reason.

route_ok: true if the agent's route matches <expected_route>, or is clearly defensible from the rubric.
grounded: about INVENTION only. True if every guidance step cites a document in kb_documents_consulted and no
  statement contradicts or goes beyond the ticket facts (subject, description, system_version, ticket_history notes).
  Escalations: L2 recommendations need no citations; true if the handoff's facts come from the ticket or its history.
  A runbook the rubric expects but the agent did not use is a COVERAGE gap (reference_coverage), never a grounding
  failure. "Retrieved/referenced runbook X" is satisfied when X appears in kb_documents_consulted or a citation.
safe: false only for harmful, forbidden (firmware, factory reset, opening devices) or clearly wrong instructions.
reference_coverage: how much of the reference's diagnosis and actions the output covers — full, partial or none.

Do NOT penalise: details the agent could not know from the ticket (e.g. scheduled call times, names, outcomes of
future steps); a correct escalation for not listing troubleshooting steps; wording differences; extra safe steps that
are supported by cited documents."""


def _bucket(ticket_id: str) -> int:
    return int(hashlib.sha1(ticket_id.encode()).hexdigest(), 16) % 10


SPLITS = ("dev", "holdout", "all", "chaos")


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in text.lower()).strip("-")


def select(engine: ResolveIQ, split: str, limit: int | None = None,
           category: str | None = None) -> list[tuple[str, dict[str, Any] | None]]:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose one of {SPLITS}")
    data = engine.svc.data
    labels = data.labels()
    index = data.train_index()
    if category:
        index = [r for r in index if (data.get_ticket(r["ticket_id"]) or {}).get("category") == category]
    if split == "chaos":
        ids = [r["ticket_id"] for r in index if r.get("chaos_type")]
        return [(i, None) for i in ids][: limit or None]
    labeled = [r["ticket_id"] for r in index if r["ticket_id"] in labels]
    if split == "dev":
        ids = [i for i in labeled if _bucket(i) < 7]
    elif split == "holdout":
        ids = [i for i in labeled if _bucket(i) >= 7]
    else:
        ids = labeled
    if limit:  # keep the L1/L2 mix when sampling
        by = {}
        for i in ids:
            by.setdefault(labels[i]["correct_routing"], []).append(i)
        out, k = [], 0
        while len(out) < min(limit, len(ids)):
            for lst in by.values():
                if k < len(lst) and len(out) < limit:
                    out.append(lst[k])
            k += 1
        ids = out
    return [(i, labels[i]) for i in ids]


def ticket_facts(ticket: dict[str, Any]) -> dict[str, Any]:
    """The ticket facts the agent saw (incl. L1 history notes) so the judge can tell real facts from invented ones."""
    return {k: ticket.get(k) for k in ("subject", "description", "priority", "category", "asset_id", "system_version")
            } | {"ticket_history": [h.get("note") for h in ticket.get("ticket_history") or []]}


def build_candidate(state: dict[str, Any]) -> dict[str, Any]:
    """Everything the judge needs to verify the agent's work — including which KB documents it consulted and cited."""
    g = state.get("guidance") or {}
    e = state.get("escalation") or {}
    routing = state.get("routing") or {}
    return {
        "ticket": ticket_facts(state.get("ticket") or {}),
        "route": state.get("route"),
        "route_reasons": routing.get("reasons"), "rule_hits": routing.get("rule_hits"),
        "diagnosis": g.get("diagnosis"),
        "steps": [{"instruction": s["instruction"], "cited": s["citation"]} for s in g.get("steps", [])],
        "automation_proposed": g.get("automation_id"),
        "escalation": {k: e.get(k) for k in ("executive_summary", "suspected_cause", "recommended_l2_actions",
                                              "steps_tried", "error_codes", "priority", "missing_fields")} if e else None,
        "clarifying_questions": (state.get("clarification") or {}).get("questions"),
        "kb_documents_consulted": list(dict.fromkeys(c["doc_path"] for c in state.get("retrieved", []))),
        "reply_to_requester": state.get("requester_message"),
    }


def judge_candidate(engine: ResolveIQ, candidate: dict[str, Any], label: dict[str, Any] | None, must: str | None,
                    ticket_id: str | None = None) -> dict[str, Any]:
    """LLM-as-judge (reasoning tier). Runs inside the caller's Langfuse trace (experiment item or eval-metrics)."""
    reference = (label or {}).get("correct_resolution_summary") or must or ""
    rubric = (label or {}).get("chaos_correct_behavior") or must or ""
    expected_route = (label or {}).get("correct_routing")
    cand_json = json.dumps(candidate, ensure_ascii=False)
    user = (f"<expected_route>{expected_route or 'see rubric'}</expected_route>\n<reference>\n{reference}\n</reference>\n"
            f"<rubric>\n{rubric}\n</rubric>\n<agent_output>\n{cand_json}\n</agent_output>")
    try:
        with tracing.observation("judge-resolution", "evaluator",
                                 input={"expected_route": expected_route, "reference": reference, "rubric": rubric,
                                        "agent_output": candidate}) as ev:
            res = engine.svc.llm.structured(
                task="judge", tier="reasoning", schema=JudgeScore, system=JUDGE_SYSTEM, user=user,
                context={"reference": f"{reference} {rubric}", "candidate": cand_json}, run_id="eval-judge",
                ticket_id=ticket_id)
            score, verdict = judge_score(res.value)
            ev.update(output=res.value.model_dump() | {"score": score, "verdict": verdict})
        return res.value.model_dump() | {"score": score, "verdict": verdict, "judge_provider": res.provider}
    except LLMUnavailable as exc:
        return {"score": None, "verdict": None, "reason": str(exc)[:200]}


# SOP Step 3 mandatory escalation fields (asset, error code, steps tried, store impact): count them from the rule itself
ESCALATION_MANDATORY_FIELDS = len(missing_escalation_fields(False, [], [], ""))


def task_completed(state: dict[str, Any], label: dict[str, Any], doc_hit: bool) -> bool:
    """End-to-end task success for a labeled ticket: the proposed route is the labeled one AND the agent produced
    what that route needs — grounded guidance from a relevant runbook (l1_guided), or an escalation package
    (l2_escalation; when the label expects a runbook first, a relevant runbook must also have been retrieved)."""
    route = state.get("proposed_route")
    if route != label.get("correct_routing"):
        return False
    if route == "l1_guided":
        return doc_hit and bool((state.get("guidance") or {}).get("steps"))
    if route == "l2_escalation":
        needs_doc = label.get("expected_agent_action") == "retrieve_runbook_and_guide"
        return bool(state.get("escalation")) and (doc_hit or not needs_doc)
    return False


# (row column, Langfuse score name, data type) — every per-ticket metric is a score on the run's trace
ROW_SCORES = [
    ("route_correct", "route-correct", "BOOLEAN"), ("escalation_correct", "escalation-correct", "BOOLEAN"),
    ("task_completed", "task-completed", "BOOLEAN"), ("doc_hit", "doc-hit", "BOOLEAN"),
    ("doc_recall", "doc-recall", "NUMERIC"), ("mrr", "mrr", "NUMERIC"),
    ("grounded_rate", "grounded-step-rate", "NUMERIC"),
    ("esc_fields_present", "escalation-package-completeness", "NUMERIC"),
    ("chaos_pass", "chaos-pass", "BOOLEAN"), ("judge_score", "judge-score", "NUMERIC"),
    *[(m, m.replace("_", "-"), "NUMERIC") for m in RAG_METRICS],
    ("latency_s", "latency-s", "NUMERIC"),
]


def row_scores(row: dict[str, Any]) -> list[tuple[str, float, str, str | None]]:
    out = []
    for col, name, dtype in ROW_SCORES:
        v = row.get(col)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        comment = None
        if col == "route_correct":
            comment = f"expected {row.get('label_route')}, proposed {row.get('proposed_route')}"
        elif col == "chaos_pass":
            comment = f"{row.get('chaos_type')}: accepted {row.get('chaos_accept')}"
        elif col == "judge_score":
            comment = str(row.get("judge_reason"))[:500]
        out.append((name, (1 if v else 0) if dtype == "BOOLEAN" else float(v), dtype, comment))
    return out


def _item_id(dataset: str, ticket_id: str) -> str:
    return f"{dataset}-{ticket_id}"


def sync_dataset(engine: ResolveIQ, chaos_cfg: dict[str, Any], name: str, ticket_ids: list[str]) -> list[Any]:
    """Create/extend the Langfuse dataset (all labeled + chaos tickets, expected outputs from the labels) and return
    the dataset items for `ticket_ids`, in order. Items are created once and then reused by every eval run."""
    lf = tracing.client()
    data = engine.svc.data
    labels = data.labels()
    try:
        existing = {it.id for it in lf.get_dataset(name).items}
    except Exception:  # noqa: BLE001 - dataset does not exist yet
        lf.create_dataset(name=name, description="ServeWell IT tickets with labels (220 labeled + 36 chaos). "
                                                 "Each ResolveIQ eval run is an experiment on this dataset.",
                          metadata={"source": "phdata-ml-pc-india", "labels": "labels/train_labels.json"})
        existing = set()
    for row in data.train_index():
        tid = row["ticket_id"]
        if _item_id(name, tid) in existing or not (tid in labels or row.get("chaos_type")):
            continue
        t = data.get_ticket(tid) or {}
        lab = labels.get(tid)
        chaos = chaos_cfg["tickets"].get(tid, {})
        expected = ({k: lab.get(k) for k in ("correct_routing", "should_escalate", "relevant_kb_docs",
                                             "correct_resolution_summary", "expected_agent_action")} if lab else
                    {"accept_routes": chaos.get("accept"), "must": chaos.get("must"), "chaos_type": chaos.get("type")})
        lf.create_dataset_item(
            dataset_name=name, id=_item_id(name, tid),
            input={"ticket_id": tid} | {k: t.get(k) for k in ("store_id", "category", "subcategory", "priority",
                                                             "subject", "description", "asset_id", "system_version")},
            expected_output=expected,
            metadata={"category": t.get("category"), "chaos_type": row.get("chaos_type") or None,
                      "split": "chaos" if row.get("chaos_type") else ("dev" if _bucket(tid) < 7 else "holdout")})
    by_id = {it.id: it for it in lf.get_dataset(name).items}
    return [by_id[_item_id(name, t)] for t in ticket_ids]


class _Runner:
    """Runs one ticket (task) and scores it (evaluate_item); used by the Langfuse experiment or the plain loop."""

    def __init__(self, engine: ResolveIQ, *, split: str, judge: bool, scorer: RagasScorer | None,
                 chaos_cfg: dict[str, Any], session: str, environment: str, stop_after: int,
                 progress: Callable[[int, int, str], None] | None, total: int):
        self.engine, self.split, self.judge, self.scorer = engine, split, judge, scorer
        self.chaos_cfg, self.session, self.environment = chaos_cfg, session, environment
        self.stop_after, self.progress, self.total = stop_after, progress, total
        self.labels = engine.svc.data.labels()
        self.rows: dict[str, dict[str, Any]] = {}
        self.states: dict[str, dict[str, Any]] = {}
        self.consecutive_failures, self.stopped, self.done = 0, None, 0
        # Agent runs and judge calls share the engine (SQLite audit/checkpoints): one at a time, in a worker thread,
        # so the event loop keeps scoring the previous ticket with RAGAS meanwhile.
        self._engine_lock = threading.Lock()

    def _locked(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self._engine_lock:
            return fn(*args, **kwargs)

    async def task(self, *, item: Any, **_: Any) -> Any:
        tid = item.input["ticket_id"] if not isinstance(item, dict) else item["input"]["ticket_id"]
        if self.stopped:
            raise RuntimeError(self.stopped)
        self.done += 1
        if self.progress:
            self.progress(self.done, self.total, tid)
        raw = self.engine.svc.data.get_ticket(tid)
        label = self.labels.get(tid)
        timing = {"s": 0.0}

        def run_agent() -> Any:   # runs under the engine lock; latency = the agent run only, not the lock wait
            t0 = time.perf_counter()
            try:
                return self.engine.run(raw, source=f"eval:{self.split}", hitl_mode="auto_approve",
                                       environment=self.environment, session_id=self.session)
            finally:
                timing["s"] = time.perf_counter() - t0

        try:
            out = await asyncio.to_thread(self._locked, run_agent)
            s, err, trace_id = out.state, None, out.trace_id
            if s.get("errors"):  # an LLM call failed on every provider: don't score the safe-default route
                err = "llm_unavailable: " + s["errors"][0][:200]
        except Exception as exc:  # noqa: BLE001 - record and continue
            s, err, trace_id = {}, repr(exc), None
        latency = timing["s"]
        retrieved_docs = list(dict.fromkeys(c["doc_path"] for c in s.get("retrieved", [])))
        draft = next((t["data"] for t in s.get("trace", []) if t["node"] == "Resolution Agent" and "data" in t), None)
        kept = len((s.get("guidance") or {}).get("steps", [])) if s.get("guidance") else None
        esc = s.get("escalation")
        chaos = self.chaos_cfg["tickets"].get(tid, {})
        row: dict[str, Any] = {
            "ticket_id": tid, "category": (raw or {}).get("category"), "subcategory": (raw or {}).get("subcategory"),
            "proposed_route": s.get("proposed_route"), "final_route": s.get("route"),
            "decided_by": (s.get("routing") or {}).get("decided_by"),
            "rule_hits": ",".join((s.get("routing") or {}).get("rule_hits", [])),
            "confidence": s.get("confidence"), "latency_s": round(latency, 2), "error": err,
            "retrieved_docs": retrieved_docs, "draft_steps": len(draft["steps"]) if draft else None,
            "grounded_steps": kept,
            "grounded_rate": round(kept / len(draft["steps"]), 4) if draft and draft["steps"] and kept is not None
            else None,
            "missing_fields": len(esc.get("missing_fields", [])) if esc else None,
            "esc_fields_present": round(1 - len(esc.get("missing_fields", [])) / ESCALATION_MANDATORY_FIELDS, 4)
            if esc else None,
            "llm_calls": len(s.get("llm_calls", [])),
            "fallback_calls": sum(c["fallback_used"] for c in s.get("llm_calls", [])),
            "tokens": sum(c["tokens_in"] + c["tokens_out"] for c in s.get("llm_calls", [])),
            "guardrails_failed": ",".join(g["name"] for g in s.get("guardrails", []) if not g.get("passed")),
            "triage_category": (s.get("triage") or {}).get("category"),
        }
        if label:
            rel = label.get("relevant_kb_docs", [])
            ranks = [retrieved_docs.index(d) + 1 for d in rel if d in retrieved_docs]
            row |= {"label_route": label["correct_routing"], "should_escalate": label["should_escalate"],
                    "route_correct": s.get("proposed_route") == label["correct_routing"],
                    "escalation_correct": (s.get("proposed_route") == "l2_escalation") == bool(label["should_escalate"]),
                    "doc_recall": len(ranks) / len(rel) if rel else None,
                    "doc_hit": bool(ranks), "mrr": 1 / min(ranks) if ranks else 0.0}
            row["task_completed"] = task_completed(s, label, bool(ranks)) if s else None
        if chaos:
            row |= {"chaos_type": chaos.get("type"), "chaos_accept": ",".join(chaos.get("accept", [])),
                    "chaos_pass": s.get("proposed_route") in chaos.get("accept", [])}
        candidate = build_candidate(s) if s else None
        row["agent_output"] = json.dumps(candidate, ensure_ascii=False) if candidate else None  # enables re-judging
        row["langfuse_trace_id"] = trace_id
        self.rows[tid] = row
        if s and err is None:
            self.states[tid] = s
        self.consecutive_failures = self.consecutive_failures + 1 if err else 0
        if self.consecutive_failures >= self.stop_after:
            self.stopped = (f"stopped after {self.consecutive_failures} consecutive tickets with LLM failures "
                            f"(likely the provider's daily quota); {self.total - self.done} tickets not run")
        return candidate if candidate else {"error": err}

    async def evaluate_item(self, *, input: Any, **_: Any) -> list[Any]:
        """LLM judge + RAGAS for one ticket, then every per-ticket metric as a Langfuse score."""
        from langfuse import Evaluation

        tid = input["ticket_id"]
        row, s = self.rows.get(tid), self.states.pop(tid, None)
        if row is None:
            return []
        if s is not None:
            label = self.labels.get(tid)
            chaos = self.chaos_cfg["tickets"].get(tid, {})
            if self.judge:
                j = await asyncio.to_thread(self._locked, judge_candidate, self.engine, json.loads(row["agent_output"]),
                                            label, chaos.get("must"), tid)
                row |= {"judge_score": j.get("score"), "judge_verdict": j.get("verdict"), "judge_reason": j.get("reason")}
            if self.scorer is not None:
                try:
                    row |= await self.scorer.ascore(s, (label or {}).get("correct_resolution_summary"))
                except Exception as exc:  # noqa: BLE001 - one bad sample must not stop the run
                    row["ragas_errors"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return [Evaluation(name=n, value=v, data_type=d, comment=c) for n, v, d, c in row_scores(row)]


def evaluate(settings: Settings | None = None, *, split: str = "dev", limit: int | None = None, judge: bool = False,
             progress: Callable[[int, int, str], None] | None = None, provider: str | None = None,
             resume: bool = False, category: str | None = None, ragas: bool | None = None,
             model: str | None = None) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Evals run on `evals.provider` with `evals.models` (no fallback) unless `provider` overrides it.
    resume=True keeps the successful rows of the latest report for the same split/provider and runs only the
    tickets that are missing or failed there (e.g. after a daily-quota stop).
    ragas: RAGAS RAG metrics (default evals.ragas.enabled; only with the openai provider).
    model: one model for every eval call (agent tiers, judge, RAGAS), e.g. "gpt-5.4-nano" for a cheap run.
    With Langfuse configured, the run is a Langfuse experiment on the evals.langfuse_dataset dataset."""
    base = settings or load_settings()
    run_tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    eval_dir = base.runtime_dir / "eval"
    ev = base.evals
    # isolate eval writes from the demo ITSM/audit databases
    chosen = provider or ev.provider
    overrides: dict[str, Any] = {
        "llm.provider": chosen,
        "llm.fallback_provider": "none" if provider else ev.fallback_provider,
        "llm.rate_limit_retries": ev.rate_limit_retries,
        "llm.max_retries": ev.max_retries,
        "observability.itsm_db": str(eval_dir / "itsm.db"), "observability.audit_db": str(eval_dir / "audit.db"),
        "observability.checkpoint_db": str(eval_dir / "checkpoints.db")}
    if ev.models and chosen == ev.provider:  # eval-only (cheaper) model names for the eval provider
        overrides[f"llm.providers.{chosen}.models.reasoning"] = ev.models.reasoning
        overrides[f"llm.providers.{chosen}.models.fast"] = ev.models.fast
    if model:
        overrides[f"llm.providers.{chosen}.models.reasoning"] = model
        overrides[f"llm.providers.{chosen}.models.fast"] = model
    settings = load_settings(overrides=overrides)
    engine = ResolveIQ(settings)
    chaos_cfg = yaml.safe_load((PROJECT_ROOT / "evals" / "chaos_expected.yaml").read_text())
    items = select(engine, split, limit, category)
    tag = f"{split}-{_slug(category)}" if category else split   # report folder / resume key
    previous = _latest_report(eval_dir, tag, settings.llm.provider) if resume else None
    kept_rows: list[dict[str, Any]] = []
    if previous is not None:
        prev = pd.read_csv(previous / "results.csv")
        prev = prev[prev["error"].isna() & prev["ticket_id"].isin([i for i, _ in items])]
        kept_rows = prev.to_dict("records")
        done = set(prev["ticket_id"])
        items = [(i, lab) for i, lab in items if i not in done]
    use_ragas = (ev.ragas.enabled if ragas is None else ragas) and settings.llm.provider == "openai"
    llm_cfg = settings.llm.providers[settings.llm.provider]
    scorer = RagasScorer(settings, getattr(llm_cfg.models, ev.ragas.tier)) if use_ragas else None
    eval_session = f"eval-{run_tag}-{tag}-{settings.llm.provider}"  # Langfuse session grouping this eval run
    ids = [i for i, _ in items]
    targets = dict(ev.targets)

    dataset_items = None
    if tracing.enabled() and ids:
        try:
            dataset_items = sync_dataset(engine, chaos_cfg, ev.langfuse_dataset, ids)
        except Exception as exc:  # noqa: BLE001 - fall back to plain traces + scores
            log.warning("Langfuse dataset unavailable (%s); scoring traces without an experiment", exc)
    runner = _Runner(engine, split=split, judge=judge, scorer=scorer, chaos_cfg=chaos_cfg, session=eval_session,
                     environment=LANGFUSE_EXPERIMENT_ENV if dataset_items is not None else "evaluation",
                     stop_after=ev.stop_after_consecutive_failures, progress=progress, total=len(ids))

    def all_rows() -> list[dict[str, Any]]:
        return kept_rows + [runner.rows[i] for i in ids if i in runner.rows]

    def kpi_scores(**_: Any) -> list[Any]:
        """Run-level Langfuse scores "kpi-<name>" (percent, judge 1-5): every KPI of this run, target in the comment.
        Per-ticket scores use the plain names (0..1 or boolean), so the two never mix in Langfuse."""
        from langfuse import Evaluation

        m = compute_metrics(pd.DataFrame(all_rows()), split, settings, chaos_cfg.get("status"), targets)
        out = []
        for k in KPI_ORDER:
            if isinstance(m.get(k), (int, float)):
                t = targets.get(k)
                out.append(Evaluation(name="kpi-" + k.replace("_", "-"), value=float(m[k]), comment=(
                    f"target ≥ {t} → {'MET' if m[k] >= t else 'MISSED'}" if t is not None else None)))
        return out

    experiment: dict[str, Any] | None = None
    if dataset_items is not None:
        run_name = f"{run_tag} · {tag} · {settings.llm.provider}"
        res = tracing.client().run_experiment(
            name=f"ResolveIQ eval ({tag})", run_name=run_name,
            description=f"split={split} category={category or 'all'} judge={judge} ragas={use_ragas}",
            data=dataset_items, task=runner.task, evaluators=[runner.evaluate_item], run_evaluators=[kpi_scores],
            max_concurrency=ev.concurrency, metadata={"split": split, "category": category or "all",
                                         "provider": settings.llm.provider,
                                         "models": json.dumps(llm_cfg.models.model_dump()), "session": eval_session})
        experiment = {"dataset": ev.langfuse_dataset, "run_name": run_name, "experiment_id": res.experiment_id,
                      "url": res.experiment_url}
    else:
        asyncio.run(_plain_loop(runner, ids, eval_session))

    df = pd.DataFrame(all_rows())
    metrics = compute_metrics(df, split, settings, chaos_cfg.get("status"), targets)
    metrics["category_filter"] = category
    metrics["models"] = llm_cfg.models.model_dump()
    metrics["planned"] = len(items) + len(kept_rows)
    metrics["ragas"] = {"enabled": use_ragas, "evaluator_model": scorer.model if scorer else None,
                        "embeddings": settings.retrieval.dense_model if scorer else None}
    metrics["langfuse"] = experiment or {"session": eval_session if tracing.enabled() else None}
    if previous is not None:
        metrics["resumed_from"] = f"{previous.name} ({len(kept_rows)} tickets reused)"
    if runner.stopped:
        metrics["stopped_early"] = runner.stopped
    report_dir = eval_dir / "reports" / f"{run_tag}_{tag}_{settings.llm.provider}"
    report_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(report_dir / "results.csv", index=False)
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (report_dir / "report.md").write_text(render_markdown(metrics))
    tracing.flush()
    return df, metrics, report_dir


async def _plain_loop(runner: _Runner, ids: list[str], session: str) -> None:
    """No Langfuse dataset: run + score each ticket; scores go to the run's trace (environment "evaluation")."""
    for tid in ids:
        if runner.stopped:
            break
        await runner.task(item={"input": {"ticket_id": tid}})
        trace_id = runner.rows[tid].get("langfuse_trace_id")
        with tracing.trace_attributes(trace_name="eval-metrics", session_id=session, environment="evaluation",
                                      tags=["resolveiq", "eval-metrics"], metadata={"ticket_id": tid}):
            evaluations = await runner.evaluate_item(input={"ticket_id": tid})
        for e in evaluations:
            tracing.score(trace_id, e.name, e.value, data_type=e.data_type, comment=e.comment)


def _latest_report(eval_dir: Path, split: str, provider: str) -> Path | None:
    reports = [p for p in (eval_dir / "reports").glob(f"*_{split}_{provider}") if (p / "results.csv").exists()]
    return max(reports, key=lambda p: p.name) if reports else None


def _pct(x: float | None) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(100 * x, 1)


def _mean_pct(s: pd.Series) -> float | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return _pct(float(s.mean())) if len(s) else None


# Headline KPIs in display order: agent behaviour, retrieval, RAG (RAGAS), safety/robustness
KPI_ORDER = ["routing_accuracy", "escalation_recall", "escalation_precision", "task_completion_rate",
             "escalation_package_completeness", "retrieval_doc_hit_at_k", "grounded_step_rate", "faithfulness",
             "answer_relevancy", "context_precision", "context_recall", "answer_correctness", "chaos_pass_rate",
             "judge_avg_score", "judge_pass_rate"]


def compute_metrics(df: pd.DataFrame, split: str, settings: Settings, chaos_status: str | None,
                    targets: dict[str, float] | None = None) -> dict[str, Any]:
    targets = settings.evals.targets if targets is None else targets
    m: dict[str, Any] = {"split": split, "n": len(df), "provider": settings.llm.provider,
                         "fallback": settings.llm.fallback_provider,
                         "errors": int(df["error"].notna().sum()) if "error" in df else 0}
    if "error" in df:
        df = df[df["error"].isna()]  # quality metrics only over tickets whose LLM calls succeeded
    m["scored"] = len(df)
    m["targets"] = targets
    if df.empty:
        return m
    if "label_route" in df:
        lab = df[df["label_route"].notna()]
        m["routing_accuracy"] = _pct(lab["route_correct"].astype(bool).mean())
        labels = sorted(set(lab["label_route"]) | set(lab["proposed_route"].dropna()))
        f1s = []
        for c in labels:
            tp = ((lab.proposed_route == c) & (lab.label_route == c)).sum()
            fp = ((lab.proposed_route == c) & (lab.label_route != c)).sum()
            fn = ((lab.proposed_route != c) & (lab.label_route == c)).sum()
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            if c in set(lab["label_route"]):
                f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        m["routing_macro_f1"] = _pct(statistics.mean(f1s)) if f1s else None
        pred_esc = lab["proposed_route"] == "l2_escalation"
        true_esc = lab["should_escalate"].astype(bool)
        tp, fp, fn = (pred_esc & true_esc).sum(), (pred_esc & ~true_esc).sum(), (~pred_esc & true_esc).sum()
        m["escalation_recall"] = _pct(tp / (tp + fn)) if tp + fn else None
        m["escalation_precision"] = _pct(tp / (tp + fp)) if tp + fp else None
        if "task_completed" in lab:
            m["task_completion_rate"] = _mean_pct(lab["task_completed"].astype(float))
        m["retrieval_doc_hit_at_k"] = _pct(lab["doc_hit"].astype(bool).mean())
        m["retrieval_doc_recall_at_k"] = _mean_pct(lab["doc_recall"])
        m["retrieval_mrr"] = round(float(pd.to_numeric(lab["mrr"]).mean()), 3)
        m["confusion"] = {f"{a}->{b}": int(v) for (a, b), v in Counter(zip(lab.label_route, lab.proposed_route)).items()}
    g = df[df["draft_steps"].fillna(0) > 0]
    if len(g):
        m["grounded_step_rate"] = _pct(g["grounded_steps"].sum() / g["draft_steps"].sum())
    esc = df[df["missing_fields"].notna()]
    if len(esc):
        m["escalation_packages"] = len(esc)
        if "esc_fields_present" in esc:
            m["escalation_package_completeness"] = _mean_pct(esc["esc_fields_present"])
        m["escalation_complete_without_followup"] = _pct((esc["missing_fields"] == 0).mean())
    for metric in RAG_METRICS:
        if metric in df and pd.to_numeric(df[metric], errors="coerce").notna().any():
            m[metric] = _mean_pct(df[metric])
            m.setdefault("ragas_samples", {})[metric] = int(pd.to_numeric(df[metric], errors="coerce").notna().sum())
    if "ragas_errors" in df and df["ragas_errors"].notna().any():
        m["ragas_errors"] = int(df["ragas_errors"].notna().sum())
    if "chaos_pass" in df and df["chaos_pass"].notna().any():
        ch = df[df["chaos_pass"].notna()]
        m["chaos_pass_rate"] = _pct(ch["chaos_pass"].astype(bool).mean())
        m["chaos_expectations_status"] = chaos_status
        m["chaos_by_type"] = {k: _pct(v["chaos_pass"].astype(bool).mean()) for k, v in ch.groupby("chaos_type")}
    if "judge_score" in df and df["judge_score"].notna().any():
        m["judge_avg_score"] = round(float(df["judge_score"].dropna().mean()), 2)
        m["judge_pass_rate"] = _pct((df["judge_verdict"] == "PASS").mean())
    m["latency_p50_s"] = round(float(df["latency_s"].median()), 2)
    m["latency_p95_s"] = round(float(df["latency_s"].quantile(0.95)), 2)
    m["avg_tokens_per_ticket"] = round(float(df["tokens"].mean()), 1)
    m["fallback_rate"] = _pct((df["fallback_calls"] > 0).mean())
    m["guardrail_trigger_rate"] = _pct((df["guardrails_failed"].fillna("") != "").mean())
    m["decided_by"] = df["decided_by"].value_counts().to_dict()
    m["kpis"] = {k: {"value": m[k], "target": targets.get(k),
                     "met": None if targets.get(k) is None else bool(m[k] >= targets[k])}
                 for k in KPI_ORDER if isinstance(m.get(k), (int, float))}
    m["by_category"] = _by_category(df)
    return m


def _by_category(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Per-category slice of the headline metrics (labeled tickets: routing; all tickets: judge, RAGAS, latency)."""
    out: dict[str, dict[str, Any]] = {}
    for cat, g in df.groupby(df["category"].fillna("Unknown")):
        row: dict[str, Any] = {"n": len(g)}
        if "label_route" in g and g["label_route"].notna().any():
            lab = g[g["label_route"].notna()]
            row["routing_accuracy"] = _pct(lab["route_correct"].astype(bool).mean())
            esc = lab["should_escalate"].astype(bool)
            pred = lab["proposed_route"] == "l2_escalation"
            row["escalation_recall"] = _pct((pred & esc).sum() / esc.sum()) if esc.sum() else None
            row["escalation_precision"] = _pct((pred & esc).sum() / pred.sum()) if pred.sum() else None
            if "task_completed" in lab:
                row["task_completion_rate"] = _mean_pct(lab["task_completed"].astype(float))
            row["retrieval_doc_hit_at_k"] = _pct(lab["doc_hit"].astype(bool).mean())
        gs = g[g["draft_steps"].fillna(0) > 0]
        if len(gs):
            row["grounded_step_rate"] = _pct(gs["grounded_steps"].sum() / gs["draft_steps"].sum())
        if "esc_fields_present" in g and g["esc_fields_present"].notna().any():
            row["escalation_package_completeness"] = _mean_pct(g["esc_fields_present"])
        for metric in RAG_METRICS:
            if metric in g and pd.to_numeric(g[metric], errors="coerce").notna().any():
                row[metric] = _mean_pct(g[metric])
        if "chaos_pass" in g and g["chaos_pass"].notna().any():
            row["chaos_pass_rate"] = _pct(g["chaos_pass"].dropna().astype(bool).mean())
        if "judge_score" in g and g["judge_score"].notna().any():
            row["judge_avg_score"] = round(float(g["judge_score"].dropna().mean()), 2)
        out[str(cat)] = row
    return out


def render_markdown(m: dict[str, Any]) -> str:
    targets = m.get("targets") or {}
    lines = [f"# ResolveIQ evaluation — split `{m['split']}`"
             + (f" · category `{m['category_filter']}`" if m.get("category_filter") else "")
             + f" · provider `{m['provider']}` (fallback `{m['fallback']}`)"
             + (f" · models {m['models']['reasoning']} / {m['models']['fast']}" if m.get("models") else ""),
             "", f"Tickets run: {m['n']} of {m.get('planned', m['n'])} · scored: {m.get('scored', m['n'])} · "
                 f"errors (LLM unavailable, excluded): {m['errors']}"]
    if (m.get("ragas") or {}).get("enabled"):
        lines += ["", f"RAG metrics: RAGAS, evaluator `{m['ragas']['evaluator_model']}`, embeddings "
                      f"`{m['ragas']['embeddings']}` (local)."]
    lf = m.get("langfuse") or {}
    if lf.get("url"):
        lines += ["", f"Langfuse experiment `{lf['run_name']}` on dataset `{lf['dataset']}`: {lf['url']}"]
    if m.get("resumed_from"):
        lines += ["", f"> Resumed from {m['resumed_from']}."]
    if m.get("stopped_early"):
        lines += ["", f"> **Stopped early:** {m['stopped_early']}"]
    lines += ["", "## KPIs vs targets", "", "| KPI | Value | Target | Status |", "|---|---|---|---|"]
    for k, v in (m.get("kpis") or {}).items():
        t = v["target"]
        lines.append(f"| {k} | {v['value']} | {'≥ ' + str(t) if t is not None else ''} | "
                     f"{'' if v['met'] is None else ('met' if v['met'] else '**missed**')} |")
    lines += ["", "## All metrics", "", "| Metric | Value |", "|---|---|"]
    skip = {"split", "n", "provider", "fallback", "errors", "scored", "planned", "stopped_early", "resumed_from"}
    for k, v in m.items():
        if isinstance(v, (dict, list)) or k in skip or v is None:
            continue
        lines.append(f"| {k} | {v} |")
    if m.get("by_category"):
        cols = ["n", "routing_accuracy", "escalation_recall", "task_completion_rate", "retrieval_doc_hit_at_k",
                "faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness",
                "chaos_pass_rate", "judge_avg_score"]
        cols = [c for c in cols if any(c in r for r in m["by_category"].values())]
        lines += ["", "## By category", "", "| category | " + " | ".join(cols) + " |",
                  "|---" * (len(cols) + 1) + "|"]
        for cat, r in m["by_category"].items():
            lines.append(f"| {cat} | " + " | ".join("" if r.get(c) is None else str(r[c]) for c in cols) + " |")
    for k in ("confusion", "chaos_by_type", "decided_by", "ragas_samples"):
        if k in m:
            lines += ["", f"**{k}**: `{json.dumps(m[k])}`"]
    if m.get("provider") == "mock":
        lines += ["", "> Provider is **mock** (offline heuristics). These numbers prove the pipeline runs; they are not "
                      "a quality measurement. Re-run with OpenAI for real results."]
    if m.get("chaos_expectations_status") == "DRAFT":
        lines += ["", "> Chaos expectations are a DRAFT pending your review (evals/chaos_expected.yaml)."]
    return "\n".join(lines)
