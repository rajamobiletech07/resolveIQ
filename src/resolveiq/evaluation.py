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

import hashlib
import json
import statistics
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
from resolveiq.schemas import JudgeScore, judge_score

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
                    session_id: str | None = None, ticket_id: str | None = None) -> dict[str, Any]:
    reference = (label or {}).get("correct_resolution_summary") or must or ""
    rubric = (label or {}).get("chaos_correct_behavior") or must or ""
    expected_route = (label or {}).get("correct_routing")
    cand_json = json.dumps(candidate, ensure_ascii=False)
    user = (f"<expected_route>{expected_route or 'see rubric'}</expected_route>\n<reference>\n{reference}\n</reference>\n"
            f"<rubric>\n{rubric}\n</rubric>\n<agent_output>\n{cand_json}\n</agent_output>")
    try:
        with tracing.trace_attributes(trace_name="judge-resolution", session_id=session_id, environment="evaluation",
                                      tags=["resolveiq", "eval-judge"], metadata={"ticket_id": ticket_id}):
            with tracing.observation("judge-resolution", "evaluator",
                                     input={"expected_route": expected_route, "reference": reference, "rubric": rubric,
                                            "agent_output": candidate}) as ev:
                res = engine.svc.llm.structured(
                    task="judge", tier="reasoning", schema=JudgeScore, system=JUDGE_SYSTEM, user=user,
                    context={"reference": f"{reference} {rubric}", "candidate": cand_json}, run_id="eval-judge")
                score, verdict = judge_score(res.value)
                ev.update(output=res.value.model_dump() | {"score": score, "verdict": verdict})
        return res.value.model_dump() | {"score": score, "verdict": verdict, "judge_provider": res.provider}
    except LLMUnavailable as exc:
        return {"score": None, "verdict": None, "reason": str(exc)[:200]}


def evaluate(settings: Settings | None = None, *, split: str = "dev", limit: int | None = None, judge: bool = False,
             progress: Callable[[int, int, str], None] | None = None, provider: str | None = None,
             resume: bool = False, category: str | None = None) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Evals run on `evals.provider` with `evals.models` (no fallback) unless `provider` overrides it.
    resume=True keeps the successful rows of the latest report for the same split/provider and runs only the
    tickets that are missing or failed there (e.g. after a daily-quota stop)."""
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
    eval_session = f"eval-{run_tag}-{tag}-{settings.llm.provider}"  # Langfuse session grouping this eval run
    rows = []
    consecutive_failures, stopped = 0, None
    for n, (tid, label) in enumerate(items, 1):
        if consecutive_failures >= ev.stop_after_consecutive_failures:
            stopped = (f"stopped after {consecutive_failures} consecutive tickets with LLM failures "
                       f"(likely the provider's daily quota); {len(items) - n + 1} tickets not run")
            break
        if progress:
            progress(n, len(items), tid)
        raw = engine.svc.data.get_ticket(tid)
        t0 = time.perf_counter()
        try:
            out = engine.run(raw, source=f"eval:{split}", hitl_mode="auto_approve", environment="evaluation",
                             session_id=eval_session)
            s, err, trace_id = out.state, None, out.trace_id
            if s.get("errors"):  # an LLM call failed on every provider: don't score the safe-default route
                err = "llm_unavailable: " + s["errors"][0][:200]
        except Exception as exc:  # noqa: BLE001 - record and continue
            s, err, trace_id = {}, repr(exc), None
        latency = time.perf_counter() - t0
        retrieved_docs = list(dict.fromkeys(c["doc_path"] for c in s.get("retrieved", [])))
        draft = next((t["data"] for t in s.get("trace", []) if t["node"] == "Resolution Agent" and "data" in t), None)
        kept = len((s.get("guidance") or {}).get("steps", [])) if s.get("guidance") else None
        chaos = chaos_cfg["tickets"].get(tid, {})
        row = {
            "ticket_id": tid, "category": (raw or {}).get("category"), "subcategory": (raw or {}).get("subcategory"),
            "proposed_route": s.get("proposed_route"), "final_route": s.get("route"),
            "decided_by": (s.get("routing") or {}).get("decided_by"),
            "rule_hits": ",".join((s.get("routing") or {}).get("rule_hits", [])),
            "confidence": s.get("confidence"), "latency_s": round(latency, 2), "error": err,
            "retrieved_docs": retrieved_docs, "draft_steps": len(draft["steps"]) if draft else None,
            "grounded_steps": kept,
            "missing_fields": len((s.get("escalation") or {}).get("missing_fields", [])) if s.get("escalation") else None,
            "llm_calls": len(s.get("llm_calls", [])), "fallback_calls": sum(c["fallback_used"] for c in s.get("llm_calls", [])),
            "tokens": sum(c["tokens_in"] + c["tokens_out"] for c in s.get("llm_calls", [])),
            "guardrails_failed": ",".join(g["name"] for g in s.get("guardrails", []) if not g.get("passed")),
            "triage_category": (s.get("triage") or {}).get("category"),
        }
        if label:
            rel = label.get("relevant_kb_docs", [])
            ranks = [retrieved_docs.index(d) + 1 for d in rel if d in retrieved_docs]
            row |= {"label_route": label["correct_routing"], "should_escalate": label["should_escalate"],
                    "route_correct": s.get("proposed_route") == label["correct_routing"],
                    "doc_recall": len(ranks) / len(rel) if rel else None,
                    "doc_hit": bool(ranks), "mrr": 1 / min(ranks) if ranks else 0.0}
        if chaos:
            row |= {"chaos_type": chaos.get("type"), "chaos_accept": ",".join(chaos.get("accept", [])),
                    "chaos_pass": s.get("proposed_route") in chaos.get("accept", [])}
        candidate = build_candidate(s) if s else None
        row["agent_output"] = json.dumps(candidate, ensure_ascii=False) if candidate else None  # enables re-judging
        if judge and s:
            j = judge_candidate(engine, candidate, label, chaos.get("must"), eval_session, tid)
            row |= {"judge_score": j.get("score"), "judge_verdict": j.get("verdict"), "judge_reason": j.get("reason")}
        if err is None:
            _score_trace(trace_id, row)
        row["langfuse_trace_id"] = trace_id
        rows.append(row)
        consecutive_failures = consecutive_failures + 1 if err else 0
    df = pd.DataFrame(kept_rows + rows)
    metrics = compute_metrics(df, split, settings, chaos_cfg.get("status"))
    metrics["category_filter"] = category
    metrics["models"] = settings.llm.providers[settings.llm.provider].models.model_dump() \
        if settings.llm.provider in settings.llm.providers else None
    metrics["planned"] = len(items) + len(kept_rows)
    if previous is not None:
        metrics["resumed_from"] = f"{previous.name} ({len(kept_rows)} tickets reused)"
    if stopped:
        metrics["stopped_early"] = stopped
    report_dir = eval_dir / "reports" / f"{run_tag}_{tag}_{settings.llm.provider}"
    report_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(report_dir / "results.csv", index=False)
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (report_dir / "report.md").write_text(render_markdown(metrics))
    tracing.flush()
    return df, metrics, report_dir


def _latest_report(eval_dir: Path, split: str, provider: str) -> Path | None:
    reports = [p for p in (eval_dir / "reports").glob(f"*_{split}_{provider}") if (p / "results.csv").exists()]
    return max(reports, key=lambda p: p.name) if reports else None


def _score_trace(trace_id: str | None, row: dict[str, Any]) -> None:
    """Attach eval results to the run's Langfuse trace (environment "evaluation") for filtering and dashboards."""
    if not trace_id:
        return
    if "route_correct" in row:
        tracing.score(trace_id, "route-correct", 1 if row["route_correct"] else 0, data_type="BOOLEAN",
                      comment=f"expected {row.get('label_route')}, proposed {row.get('proposed_route')}")
    if "chaos_pass" in row:
        tracing.score(trace_id, "chaos-pass", 1 if row["chaos_pass"] else 0, data_type="BOOLEAN",
                      comment=f"{row.get('chaos_type')}: accepted {row.get('chaos_accept')}")
    if row.get("judge_score") is not None:
        tracing.score(trace_id, "judge-score", float(row["judge_score"]), data_type="NUMERIC",
                      comment=str(row.get("judge_reason"))[:500])


def _pct(x: float | None) -> float | None:
    return None if x is None else round(100 * x, 1)


def compute_metrics(df: pd.DataFrame, split: str, settings: Settings, chaos_status: str | None) -> dict[str, Any]:
    m: dict[str, Any] = {"split": split, "n": len(df), "provider": settings.llm.provider,
                         "fallback": settings.llm.fallback_provider, "errors": int(df["error"].notna().sum())}
    df = df[df["error"].isna()]  # quality metrics only over tickets whose LLM calls succeeded
    m["scored"] = len(df)
    if df.empty:
        return m
    if "label_route" in df:
        lab = df[df["label_route"].notna()]
        m["routing_accuracy"] = _pct(lab["route_correct"].mean())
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
        m["retrieval_doc_hit_at_k"] = _pct(lab["doc_hit"].mean())
        m["retrieval_doc_recall_at_k"] = _pct(lab["doc_recall"].mean())
        m["retrieval_mrr"] = round(float(lab["mrr"].mean()), 3)
        m["confusion"] = {f"{a}->{b}": int(v) for (a, b), v in Counter(zip(lab.label_route, lab.proposed_route)).items()}
    g = df[df["draft_steps"].fillna(0) > 0]
    if len(g):
        m["grounded_step_rate"] = _pct(g["grounded_steps"].sum() / g["draft_steps"].sum())
    esc = df[df["missing_fields"].notna()]
    if len(esc):
        m["escalation_packages"] = len(esc)
        m["escalation_complete_without_followup"] = _pct((esc["missing_fields"] == 0).mean())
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
    m["by_category"] = _by_category(df)
    return m


def _by_category(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Per-category slice of the headline metrics (labeled tickets: routing; all tickets: judge, latency)."""
    out: dict[str, dict[str, Any]] = {}
    for cat, g in df.groupby(df["category"].fillna("Unknown")):
        row: dict[str, Any] = {"n": len(g)}
        if "label_route" in g and g["label_route"].notna().any():
            lab = g[g["label_route"].notna()]
            row["routing_accuracy"] = _pct(lab["route_correct"].astype(bool).mean())
            esc = lab["should_escalate"].astype(bool)
            pred = lab["proposed_route"] == "l2_escalation"
            row["escalation_recall"] = _pct((pred & esc).sum() / esc.sum()) if esc.sum() else None
            row["retrieval_doc_hit_at_k"] = _pct(lab["doc_hit"].astype(bool).mean())
        if "chaos_pass" in g and g["chaos_pass"].notna().any():
            row["chaos_pass_rate"] = _pct(g["chaos_pass"].dropna().astype(bool).mean())
        if "judge_score" in g and g["judge_score"].notna().any():
            row["judge_avg_score"] = round(float(g["judge_score"].dropna().mean()), 2)
        out[str(cat)] = row
    return out


TARGETS = {"routing_accuracy": 85, "escalation_recall": 95, "escalation_precision": 75, "retrieval_doc_hit_at_k": 90,
           "grounded_step_rate": 95, "chaos_pass_rate": 80}


def render_markdown(m: dict[str, Any]) -> str:
    lines = [f"# ResolveIQ evaluation — split `{m['split']}`"
             + (f" · category `{m['category_filter']}`" if m.get("category_filter") else "")
             + f" · provider `{m['provider']}` (fallback `{m['fallback']}`)"
             + (f" · models {m['models']['reasoning']} / {m['models']['fast']}" if m.get("models") else ""),
             "", f"Tickets run: {m['n']} of {m.get('planned', m['n'])} · scored: {m.get('scored', m['n'])} · "
                 f"errors (LLM unavailable, excluded): {m['errors']}"]
    if m.get("resumed_from"):
        lines += ["", f"> Resumed from {m['resumed_from']}."]
    if m.get("stopped_early"):
        lines += ["", f"> **Stopped early:** {m['stopped_early']}"]
    lines += ["", "| Metric | Value | Target |", "|---|---|---|"]
    for k, v in m.items():
        if isinstance(v, (dict, list)) or k in ("split", "n", "provider", "fallback", "errors", "scored", "planned",
                                                 "stopped_early", "resumed_from"):
            continue
        tgt = TARGETS.get(k)
        lines.append(f"| {k} | {v} | {'≥ ' + str(tgt) if tgt else ''} |")
    for k in ("confusion", "chaos_by_type", "decided_by"):
        if k in m:
            lines += ["", f"**{k}**: `{json.dumps(m[k])}`"]
    if m.get("provider") == "mock":
        lines += ["", "> Provider is **mock** (offline heuristics). These numbers prove the pipeline runs; they are not "
                      "a quality measurement. Re-run with OpenAI for real results."]
    if m.get("chaos_expectations_status") == "DRAFT":
        lines += ["", "> Chaos expectations are a DRAFT pending your review (evals/chaos_expected.yaml)."]
    return "\n".join(lines)
