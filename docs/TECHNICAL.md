# ResolveIQ — Technical Reference

For developers and technical reviewers. See `ARCHITECTURE.md` for the design rationale and `RUNBOOK.md` for
operations.

## 1. Stack

| Concern | Library (version installed) | Why |
|---|---|---|
| Orchestration | LangGraph 1.2 (`StateGraph`, `interrupt`, `Command`), `langgraph-checkpoint-sqlite` | explicit graph, HITL pause/resume, durable checkpoints |
| LLM clients | `langchain-openai` 1.8, `langchain-groq` 1.2, `langchain-core` 1.8 | one structured-output interface for both providers |
| Schemas | Pydantic 2 | every LLM output is validated |
| Vector search | `qdrant-client` 1.20 + Qdrant server 1.20.2 in Docker (or embedded `:memory:`) | native dense + sparse hybrid with RRF and payload filters |
| Embeddings | `fastembed` 0.9 (ONNX, CPU): `BAAI/bge-small-en-v1.5`, `Qdrant/bm25` | free, local, no API dependency |
| Structured data | DuckDB 2.0 | SQL over CSV/JSON, Snowflake-like |
| API | FastAPI + uvicorn | REST layer for the React frontend (docs/API.md) |
| UI | React 19 + Vite + Tailwind (`../../resolveIQfrontend`) | see that project's README |
| Tracing | Langfuse Python SDK 5.2 + self-hosted Langfuse 4.83 | see docs/OBSERVABILITY.md |
| Long-term memory | LangGraph `SqliteStore` + sqlite-vec + fastembed | see docs/MEMORY.md |
| Tests | pytest 9 | 60 tests |
| Runtime | Python 3.12, `uv` | `onnxruntime` pinned to a release with Intel-Mac wheels via `tool.uv.required-environments` |

## 2. Repository layout

```
ResolveIQ/
  main.py                      CLI: status | ingest | run | chat | eval | api
  config/settings.yaml         providers, models, eval models, thresholds, category scope, HITL policy, paths
  infra/qdrant/                Qdrant server (docker compose)
  config/automations.yaml      pre-approved automation catalog (simulated)
  .env / .env.example          API keys (OPENAI_API_KEY, GROQ_API_KEY, LANGFUSE_*)
  src/resolveiq/
    config.py                  typed settings (Pydantic), env overrides, placeholder detection
    schemas.py                 Ticket, TriageResult, Enrichment, RetrievedChunk, RoutingDecision, Guidance,
                               EscalationPackage, ClarificationRequest, GuardrailResult, JudgeScore, HITLDecision
    services.py                wires the platform building blocks once
    engine.py                  ResolveIQ.run / run_text / resume / get  (public API)
    graph.py                   LangGraph wiring
    evaluation.py              eval harness + metrics + markdown report
    test_messages.py           prepared chat test messages (served by the API)
    api/                       FastAPI app (app.py) + runtime (engines per provider, batch jobs)
    memory/store.py            long-term per-store memory (SqliteStore)
    agents/
      state.py                 AgentState (append-only trace/guardrails/llm_calls/errors)
      prompts.py               system prompts; ticket wrapped in <ticket> as untrusted data
      intake.py                input_guard, triage
      context.py               enrich (tools), retrieve (hybrid RAG)
      router.py                rules → LLM → safe default
      resolution.py            resolve, output_guard, escalate, clarify, redirect
      action.py                hitl_gate, act (ITSM write-back, notifications, requester reply)
    rules/sop_rules.py         priority overrides, SLA deadlines, routing rules, mandatory fields
    guardrails/                input_guard, grounding, policy, confidence, pii
    llm/provider.py            LLMGateway: fallback chain, schema retries, tokens/cost, audit
    llm/mock.py                offline deterministic provider
    platform_sim/              data_service (DuckDB), kb_index (Qdrant), itsm_mock (SQLite + catalog)
    observability/             audit (SQLite), tracing (Langfuse SDK v5: observations, masking, scores)
  scripts/                     langfuse_local.sh (self-hosted Langfuse)
  evals/                       run_eval.py, chaos_expected.yaml (DRAFT)
  tests/                       rules, guardrails, platform, end-to-end, tracing, memory, API
  runtime/                     (git-ignored) audit.db, itsm.db, checkpoints.db, kb_cache.npz, kb_chunks.json, eval/
```

## 3. Public API

```python
from resolveiq.config import load_settings
from resolveiq.engine import ResolveIQ

engine = ResolveIQ(load_settings(overrides={"llm.provider": "mock"}))   # or ResolveIQ() for settings.yaml
out = engine.run(ticket_dict, source="api", hitl_mode="interactive")   # interactive | auto_approve | auto_reject
out.status          # "completed" | "awaiting_approval"
out.interrupt       # {"thread_id", "ticket_id", "reasons", "proposal"} when paused
out = engine.resume(out.thread_id, approved=True, reviewer="Asha", note="ok")
out.state["route"], out.state["requester_message"], out.state["trace"], out.state["guardrails"]

engine.run_text("Receipt printer PRN-0019-P2 is offline", store_id="SW-0019")   # free-text / chat intake
```

`run_id == thread_id`; it keys the audit log, the ITSM approval row and the LangGraph checkpoint.

## 4. State contract (`agents/state.py`)

| Key | Written by | Content |
|---|---|---|
| `ticket`, `withheld`, `injection_detected` | input_guard | validated ticket; fields hidden from the agent |
| `triage` | triage | `TriageResult` + `source` (provider or `heuristic_fallback`) |
| `enrichment` | enrich | `Enrichment` + `asset_id_used`, `system_version_used` |
| `retrieval_query`, `retrieved` | retrieve | query string; `RetrievedChunk` list (RRF score + cosine) |
| `routing`, `proposed_route`, `route`, `confidence`, `confidence_detail` | router (route/confidence may be updated by output_guard / hitl_gate) | decision, rule hits, decided_by |
| `guidance` / `escalation` / `clarification` / `redirect` | 5a–5d | outputs |
| `hitl` | hitl_gate | `required`, `reasons`, `decision` |
| `actions`, `requester_message`, `work_note`, `status` | act | write-backs |
| `trace`, `guardrails`, `llm_calls`, `errors` | all (append-only) | UI trace and metrics |

`proposed_route` is the agent's decision before guardrail downgrade and before any human — evals score this.

## 5. LLM gateway (`llm/provider.py`)

`LLMGateway.structured(task, tier, schema, system, user, context, run_id, ticket_id) -> LLMResult`

- Provider readiness: key present in `.env` and model names not placeholders (`<…>` or `REPLACE_ME`).
- `with_structured_output(schema, method=<settings>, include_raw=True)`; parse failure → `SchemaError` → retry on same
  provider up to `llm.max_retries` (Groq `json_validate_failed` counts as a schema failure); HTTP 429 → wait
  `retry-after` (≤ `llm.rate_limit_max_wait_s`) and retry up to `llm.rate_limit_retries` times (0 in real time, 6 in
  evals); any other exception (timeout, auth, 5xx) → next provider.
- Tokens from `usage_metadata`; cost = tokens × `price_per_million` (fill prices in settings to get cost per ticket).
- Every attempt is an `llm` event in the audit log (status ok / fallback / fail).
- `mock` provider: `llm/mock.py` implements `triage`, `route`, `resolve`, `escalate`, `clarify`, `judge` from the
  structured `context`, so it never parses prompts.

Tasks and tiers: triage=fast, route=reasoning, resolve=reasoning, escalate=reasoning, clarify=fast, judge=fast.

## 6. Guardrails reference

| Stage | Guardrail | File | On failure |
|---|---|---|---|
| input | schema validation | `guardrails/input_guard.py` | needs_clarification |
| input | label-leakage strip (`resolution_notes`, `status`) | `input_guard.py` | always applied |
| input | prompt-injection scan (regex set) | `input_guard.py` | flag, −0.20 confidence, HITL review |
| input | PII masking for persisted logs | `guardrails/pii.py` | always applied |
| process | asset in CMDB, asset type vs category | `agents/context.py` | flags + confidence penalty |
| process | unknown system/version | `rules/sop_rules.py` | L2, no guessing |
| output | schema (Pydantic) | `llm/provider.py` | retry → fallback → safe default |
| output | grounding: citation exists + ≥ 2 shared content words and overlap ≥ 0.15 | `guardrails/grounding.py` | drop step |
| output | forbidden actions | `guardrails/policy.py` | drop step |
| output | automation allow-list (id + category) | `policy.py` | drop automation |
| output | minimum grounded steps (2) | `agents/resolution.py` | downgrade to L2 |
| output | confidence gate (0.60) | `guardrails/confidence.py` | HITL review |
| action | HITL for automations, P1 paging, low confidence, outside scope (`pilot.deep_categories`), injection | `agents/action.py` | pause |

## 7. Evaluation (`evaluation.py`)

Splits: `dev` (~70% of 220 labeled, hash-stratified), `holdout` (~30%), `all`, `chaos` (36 unlabeled, scored
against `evals/chaos_expected.yaml`). `--category` restricts any split to one category; every report includes a
per-category breakdown (`metrics["by_category"]`). The judge runs on the reasoning tier.

| Metric | Definition | Target |
|---|---|---|
| routing_accuracy / macro-F1 | `proposed_route` vs `correct_routing` | ≥ 85% |
| escalation_recall / precision | `proposed_route == l2_escalation` vs `should_escalate` | ≥ 95% / ≥ 75% |
| retrieval_doc_hit_at_k, doc_recall_at_k, MRR | retrieved doc paths vs `relevant_kb_docs` (k = top_k chunks) | hit ≥ 90% |
| grounded_step_rate | steps kept by the grounding guardrail / draft steps | ≥ 95% |
| escalation_complete_without_followup | L2 packages with no missing SOP-mandatory fields | report |
| chaos_pass_rate (+ by type) | route in the accepted list | ≥ 80% |
| judge_avg_score / pass rate | LLM-as-judge vs `correct_resolution_summary` + `chaos_correct_behavior` | ≥ 4.0 |
| latency p50/p95, tokens, fallback rate, guardrail trigger rate | from run results | report |

Reports: `runtime/eval/reports/<timestamp>_<split>_<provider>/{results.csv, metrics.json, report.md}`. Eval runs use
separate DBs under `runtime/eval/`.

**Baseline with the offline mock (no keys), for reference only:** all 220 labeled → routing 71.8%, escalation recall
65.8%, precision 86.5%, retrieval doc-hit@k 96.8%, MRR 0.88, grounded-step rate 100%; chaos (draft expectations)
80.6%. Rules decide ~49% of tickets. These show the pipeline and rules work; LLM quality must be measured with OpenAI.

## 8. Configuration reference (`config/settings.yaml`)

| Key | Default | Meaning |
|---|---|---|
| `paths.dataset_dir` | `../../phdata-ml-pc-india` | dataset root (tickets, kb, data, labels) |
| `paths.platform_db` | `runtime/platform.duckdb` | DuckDB file built by `ingest`, opened read-only (unset = in-memory) |
| `llm.provider` / `fallback_provider` | openai / groq | real-time; env: `RESOLVEIQ_PROVIDER`, `RESOLVEIQ_FALLBACK_PROVIDER` |
| `llm.providers.openai.models` | gpt-5.4 / gpt-5.4-mini | reasoning / fast tier |
| `llm.providers.groq.structured_output_method` | json_schema | function_calling was unreliable on gpt-oss |
| `evals.provider` / `fallback_provider` | openai / none | evals on cheap OpenAI models, no fallback |
| `evals.models` | gpt-5.4-mini / gpt-5.4-nano | eval-only reasoning / fast models (judge = reasoning) |
| `evals.rate_limit_retries` / `stop_after_consecutive_failures` | 6 / 3 | wait out 429s; stop when quota is gone |
| `llm.providers.<p>.models.reasoning/fast` | placeholders for OpenAI | **you fill OpenAI names** |
| `llm.providers.<p>.structured_output_method` | function_calling | or json_schema / json_mode |
| `llm.providers.<p>.price_per_million` | 0 | fill for cost reporting |
| `retrieval.qdrant_mode` | server | Qdrant at `qdrant_url` (`infra/qdrant`); `embedded` = in-process, no Docker |
| `retrieval.top_k` / `prefetch_k` | 6 / 25 | chunks to agents / candidates per retriever |
| `guardrails.confidence_threshold` | 0.60 | HITL below this |
| `guardrails.min_grounded_steps` | 2 | else downgrade to L2 |
| `guardrails.grounding_min_overlap` | 0.15 | step/chunk content-word overlap |
| `guardrails.forbidden_action_terms` | list | human-only actions |
| `priority.max_shift` | 1 | cap on SOP override net change |
| `pilot.deep_categories` / `deep_subcategories` | all six categories / [] | full guided scope; a category left out needs human review for guided fixes |
| `hitl.*` | all true | which situations need a human |
| `observability.langfuse` | auto | on when LANGFUSE keys set; `off` disables |
| `observability.langfuse_environment` | development | Langfuse environment (evals use `evaluation`) |

## 9. Extending

- **New category / brand:** add runbooks to the KB folder (index rebuilds automatically on fingerprint change), add
  the category to `pilot.deep_categories`, add automations to `config/automations.yaml` (entries marked
  `status: draft` came from the runbooks and await review), add keywords to
  `kb_index.PREFIX_CATEGORY` if file names use a new prefix.
- **New rule:** add to `evaluate_routing_rules` with a rule id + test in `tests/test_rules.py`.
- **New provider:** add a block under `llm.providers` and a client branch in `LLMGateway._client`.
- **Real ITSM:** implement the `ITSM` method signatures against ServiceNow/JSM; nodes do not change.

## 10. Known limitations (be candid)

- Evals run on gpt-5.4-mini / gpt-5.4-nano while real time uses gpt-5.4 / gpt-5.4-mini: eval numbers are a
  slightly conservative estimate of production quality.
- Grounding check is lexical (cheap, explainable); paraphrased-but-wrong steps can pass — mitigated by citation
  requirement, LLM-judge in evals, and HITL for low confidence. Next step: NLI/LLM entailment check on a sample.
- Chat intake cannot detect `UNKNOWN_SYSTEM` unless a `system_version` is given (use the Ticket console for those cases).
- Chaos expectations are a draft pending your review.
- Automations for Soft Serve and Online Orders are drafts derived from the runbooks (`status: draft`); all
  automations are simulated.
- Similar-ticket search is token overlap over 26 resolved tickets; production would use the vector index.
