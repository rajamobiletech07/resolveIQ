"""RAG metrics computed with the RAGAS library (https://docs.ragas.io), used by the offline evaluation.

Per ticket the agent's run is turned into one RAGAS single-turn sample:

  user_input          the store's ticket: subject, description, system version
  response            the agent's answer: diagnosis + grounded steps, the L2 escalation package,
                      or the clarifying questions (see agent_answer())
  retrieved_contexts  the knowledge-base chunks the retriever returned (top-k)
  reference           the labeled correct_resolution_summary (labeled tickets only)

Metrics (all 0..1, reported as percent):

  faithfulness        share of the answer's claims supported by what the agent was given. The agent legitimately
                      uses ticket facts and platform data (asset, SLA, known bugs) besides the KB, so for this metric
                      only those are added to the contexts; the context metrics below use the KB chunks alone.
  answer_relevancy    how directly the answer addresses the ticket (RAGAS generates questions from the answer and
                      compares them to the ticket with embeddings)
  context_precision   are the relevant KB chunks ranked at the top (judged against the reference)
  context_recall      share of the reference's claims that the retrieved KB chunks support
  answer_correctness  factual overlap of answer and reference (F1 over claims, 75%) + semantic similarity (25%)

Chaos tickets have no reference, so they get faithfulness and answer relevancy only.
The evaluator LLM is evals.models.<evals.ragas.tier> (gpt-5.4-mini); embeddings are the local fastembed model of
retrieval.dense_model, so no extra embedding API is used. Every RAGAS LLM call is a Langfuse generation.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
from typing import Any

from resolveiq.config import Settings
from resolveiq.observability import tracing

RAG_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness")
REFERENCE_METRICS = {"context_precision", "context_recall", "answer_correctness"}


def _fastembed_embeddings(model_name: str) -> Any:
    """RAGAS embedding adapter over the same local fastembed model the retriever uses (ragas imported lazily)."""
    from fastembed import TextEmbedding
    from ragas.embeddings.base import BaseRagasEmbedding

    class FastEmbedEmbeddings(BaseRagasEmbedding):
        def __init__(self) -> None:
            super().__init__()
            self._model = TextEmbedding(model_name)

        def embed_text(self, text: str, **_: Any) -> list[float]:
            return self.embed_texts([text])[0]

        async def aembed_text(self, text: str, **_: Any) -> list[float]:
            return self.embed_text(text)

        def embed_texts(self, texts: list[str], **_: Any) -> list[list[float]]:
            return [[float(x) for x in v] for v in self._model.embed(list(texts))]

        async def aembed_texts(self, texts: list[str], **_: Any) -> list[list[float]]:
            return self.embed_texts(texts)

    return FastEmbedEmbeddings()


def ticket_question(ticket: dict[str, Any]) -> str:
    parts = [f"Subject: {ticket.get('subject') or ''}", f"Description: {ticket.get('description') or ''}"]
    if ticket.get("system_version"):
        parts.append(f"System version: {ticket['system_version']}")
    return "\n".join(parts).strip()


def agent_answer(state: dict[str, Any]) -> str:
    """The agent's substantive answer for the route it took (not the short courtesy reply)."""
    g, e, c, r = state.get("guidance"), state.get("escalation"), state.get("clarification"), state.get("redirect")
    lines: list[str] = []
    if g:
        if g.get("diagnosis"):
            lines.append(f"Likely cause: {g['diagnosis']}")
        lines += [f"{s['step']}. {s['instruction']}" for s in g.get("steps", [])]
        if g.get("verification"):
            lines.append(f"Verify: {g['verification']}")
        if g.get("if_not_resolved"):
            lines.append(f"If not resolved: {g['if_not_resolved']}")
    elif e:
        for key, label in (("executive_summary", "Summary"), ("suspected_cause", "Suspected cause"),
                           ("store_impact", "Store impact")):
            if e.get(key):
                lines.append(f"{label}: {e[key]}")
        if e.get("steps_tried"):
            lines.append("Steps already tried: " + "; ".join(map(str, e["steps_tried"])))
        if e.get("recommended_l2_actions"):
            lines.append("Recommended L2 actions: " + "; ".join(map(str, e["recommended_l2_actions"])))
    elif c:
        lines.append(f"More information is needed: {c.get('reason', '')}")
        lines += [f"- {q}" for q in c.get("questions", [])]
    elif r:
        lines.append(f"Not an IT issue: redirected to {r.get('target')} ({r.get('contact')}).")
    text = "\n".join(x for x in lines if x).strip()
    return text or (state.get("requester_message") or "").strip()


def kb_contexts(state: dict[str, Any]) -> list[str]:
    return [f"[{c['doc_path']} · {c.get('section', '')}]\n{c['text']}" for c in state.get("retrieved", []) if c.get("text")]


def grounding_contexts(state: dict[str, Any]) -> list[str]:
    """KB chunks + the ticket + the platform/tool facts the agent was given (for faithfulness only)."""
    t = state.get("ticket") or {}
    history = [h.get("note") for h in t.get("ticket_history") or [] if h.get("note")]
    ticket = ticket_question(t) + "\nTicket history (store-side steps already tried): " + (
        " | ".join(history) if history else "none recorded")
    enr = state.get("enrichment") or {}
    facts = {k: enr.get(k) for k in ("store", "asset", "known_bug", "warranty_active", "priority_reasons", "sla",
                                     "recurring_count_30d", "similar_tickets") if enr.get(k) not in (None, [], {})}
    out = kb_contexts(state) + [f"[ticket]\n{ticket}"]
    if facts:
        out.append("[platform data from tools]\n" + json.dumps(facts, ensure_ascii=False, default=str)[:4000])
    return out


def _trace_completions(client: Any) -> None:
    """Wrap this client's chat.completions.create so every call is a Langfuse `generation` with model and token
    usage, nested under the active `ragas-metrics` observation. Patches this instance only (unlike
    langfuse.openai, which patches the openai module and would double-log the agent's own LangChain calls)."""
    if not tracing.enabled():
        return
    create = client.chat.completions.create

    async def traced(*args: Any, **kwargs: Any) -> Any:
        with tracing.observation("ragas-llm", "generation", model=kwargs.get("model"), input=kwargs.get("messages"),
                                 model_parameters={k: str(v) for k, v in kwargs.items()
                                                   if k in ("max_completion_tokens", "max_tokens", "temperature")}) as gen:
            resp = await create(*args, **kwargs)
            msg = resp.choices[0].message if getattr(resp, "choices", None) else None
            out = (msg.content or [t.function.arguments for t in (msg.tool_calls or [])]) if msg else None
            usage = getattr(resp, "usage", None)
            gen.update(output=out, model=getattr(resp, "model", None) or kwargs.get("model"),
                       usage_details={"input": usage.prompt_tokens, "output": usage.completion_tokens} if usage else None)
            return resp

    client.chat.completions.create = traced


class RagasScorer:
    """Builds the five RAGAS metrics once and scores one agent run at a time (async)."""

    def __init__(self, settings: Settings, model: str):
        os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")   # RAGAS sends usage analytics unless this is set
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (AnswerCorrectness, AnswerRelevancy, ContextPrecisionWithReference,
                                               ContextRecall, Faithfulness)

        from openai import AsyncOpenAI

        cfg = settings.evals.ragas
        self.model = model
        client = AsyncOpenAI(max_retries=4, timeout=settings.llm.timeout_s)
        _trace_completions(client)   # each RAGAS call -> one Langfuse generation (no global OpenAI patching)
        llm = llm_factory(model, client=client, max_tokens=cfg.max_tokens)
        emb = _fastembed_embeddings(settings.retrieval.dense_model)
        self.metrics = {
            "faithfulness": Faithfulness(llm=llm),
            "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb, strictness=cfg.answer_relevancy_strictness),
            "context_precision": ContextPrecisionWithReference(llm=llm),
            "context_recall": ContextRecall(llm=llm),
            "answer_correctness": AnswerCorrectness(llm=llm, embeddings=emb),
        }

    async def ascore(self, state: dict[str, Any], reference: str | None) -> dict[str, Any]:
        """Returns {metric: 0..1 or None, "ragas_errors": "..."}; a metric that does not apply is None."""
        question = ticket_question(state.get("ticket") or {})
        answer = agent_answer(state)
        kb = kb_contexts(state)
        calls: dict[str, Any] = {}
        if answer and question:
            if kb:
                calls["faithfulness"] = self.metrics["faithfulness"].ascore(
                    user_input=question, response=answer, retrieved_contexts=grounding_contexts(state))
            calls["answer_relevancy"] = self.metrics["answer_relevancy"].ascore(user_input=question, response=answer)
        if reference and question:
            if kb:
                calls["context_precision"] = self.metrics["context_precision"].ascore(
                    user_input=question, reference=reference, retrieved_contexts=kb)
                calls["context_recall"] = self.metrics["context_recall"].ascore(
                    user_input=question, retrieved_contexts=kb, reference=reference)
            if answer:
                calls["answer_correctness"] = self.metrics["answer_correctness"].ascore(
                    user_input=question, response=answer, reference=reference)
        out: dict[str, Any] = {m: None for m in RAG_METRICS}
        errors = []
        with tracing.observation("ragas-metrics", "evaluator",
                                 input={"user_input": question, "response": answer, "reference": reference,
                                        "kb_contexts": [c[:300] for c in kb], "model": self.model}) as obs:
            results = await asyncio.gather(*calls.values(), return_exceptions=True)
            for name, res in zip(calls, results):
                if isinstance(res, Exception):
                    errors.append(f"{name}: {type(res).__name__}: {str(res)[:150]}")
                    continue
                value = float(res.value) if res.value is not None else math.nan
                out[name] = None if math.isnan(value) else round(value, 4)
            obs.update(output={k: v for k, v in out.items()} | ({"errors": errors} if errors else {}))
        out["ragas_errors"] = " | ".join(errors) or None
        return out
