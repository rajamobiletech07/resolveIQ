# ResolveIQ — Observability with Langfuse

Built with the Langfuse Agent Skill (`.claude/skills/langfuse`, from github.com/langfuse/skills) and the current
Langfuse docs, against **self-hosted Langfuse v4 (4.83)** in Docker and **Python SDK v5.2**.

## 1. What you get

| Question | Where in Langfuse |
|---|---|
| What did the agent do for this ticket, step by step, and why? | **Traces** → `handle-ticket` → trace tree / agent graph |
| Which knowledge-base sections did it see and cite? | `search-knowledge-base` (retriever) output, `generate-guidance` input |
| Which model answered, how many tokens, how long, what did it reason? | `generation` observations (model, usage incl. reasoning tokens, `additional_kwargs.reasoning_content`) |
| Did the fallback kick in? Why? | generation metadata `provider`, `fallback`, `earlier_failures`; failed calls are `ERROR` generations |
| Which guardrails fired? | `guardrail` observations; failed checks are `WARNING` level (filter by level) |
| What did the human decide? | `await-human-approval` in the `resume-ticket` trace + `human-approval` score on both traces |
| How is a whole chat / approval flow connected? | **Sessions** (one per chat conversation; one per approval thread) |
| Which stores generate most incidents / cost? | **Users** = store id (`SW-0019`) — no personal data |
| How good is the agent on the labeled set? | **Datasets** → `servewell-tickets` → **Experiments** (one per eval run, side-by-side comparison); per-ticket scores (`route-correct`, `task-completed`, `faithfulness`, `context-recall`, `judge-score`, …) and run-level `kpi-*` scores |

## 2. Trace design

One trace per unit of work (Langfuse best practice):

| Trace name | Root type | Root input | Root output | Created by |
|---|---|---|---|---|
| `handle-ticket` | agent | ticket id, subject, description, store/asset id, reported category/priority | route, status, reply to requester (or `awaiting_approval` + reasons) | `ResolveIQ.run` |
| `resume-ticket` | agent | approved / reviewer / note / approval reasons | final route, status, reply | `ResolveIQ.resume` |
| `judge-resolution` | evaluator | reference, rubric, agent output | judge score | eval harness `--judge` |

Root metadata: `proposed_route`, `decided_by` (rule / llm / safe_default), `rule_hits`, `confidence`, `category`,
`priority`, `in_pilot_scope`, `guardrails_failed`, `llm_providers`, `fallback_used`.
Propagated attributes (on every observation): `session_id`, `user_id` (store id), `tags` (`resolveiq`, source),
`version` (app version), `environment`, metadata `thread_id`, `ticket_id`, `source`.

Observation tree (names are an API — evaluators and dashboards target them; keep them stable):

```
handle-ticket                     agent
├─ check-input                    guardrail   ├─ check-label-leakage-strip / -schema-validation / -prompt-injection-scan / -pii-masking
├─ triage-ticket                  agent       └─ classify-ticket            generation
├─ recall-store-memory            retriever   (chat runs: store facts + past tickets + repeat-issue detection)
├─ enrich-ticket                  chain       ├─ lookup-asset · lookup-store · lookup-known-bugs · compute-priority · lookup-sla   tool
│                                             └─ find-similar-tickets       retriever
├─ search-knowledge-base          retriever   (input: query + category filter; output: chunks with cosine/RRF + text preview)
├─ route-ticket                   agent       ├─ apply-sop-rules            tool
│                                             └─ decide-route               generation   (only when no SOP rule forces the route)
├─ guide-resolution               agent       └─ generate-guidance          generation   (L1 routes)
├─ check-output                   chain       └─ check-grounding-check / -forbidden-action-policy / -automation-allowlist / -minimum-grounded-steps / -confidence-gate   guardrail
├─ escalate-ticket                agent       └─ summarize-escalation       generation   (L2 route)
├─ request-clarification          agent       └─ write-clarifying-questions generation
├─ redirect-non-it                tool
├─ await-human-approval           span        (output: paused_for_human_approval, or the decision)
├─ apply-actions                  chain       └─ run-automation · update-itsm-ticket · post-ticket-comments · send-notification   tool
└─ update-store-memory            chain       └─ extract-store-facts        generation   (chat runs)
```

Design choices:
- **LangChain integration for LLM calls** (`langfuse.langchain.CallbackHandler`), attached to the chat model only
  (model-level callback). Result: exactly one `generation` per model call with model, tokens, cost and reasoning — and
  none of LangChain's structured-output plumbing (`RunnableParallel`, `PydanticOutputParser`, …), which cut the first
  audited trace from 58 to 26 observations.
- **The LangGraph graph is not traced via callbacks** (that would dump the full state into every node). Nodes are
  traced explicitly in `graph.traced()` with curated input/output.
- **Mock provider** calls are recorded as manual generations (`mock-fast` / `mock-reasoning`, 0 tokens).
- **HITL pause** is control flow, not an error: the node records `paused_for_human_approval` and re-raises LangGraph's
  interrupt after the observation closes.

## 3. Privacy (masking)

- Export-time masking with the SDK's recommended `mask_otel_spans` hook (`observability/tracing.py`): phone numbers,
  e-mails (except `@servewell.in` service addresses), card numbers, `submitted_by` / `contact_phone` /
  `region_manager` / `support_phone` fields, and greeting names ("Hi Lakshmi" → "Hi [NAME]").
- Fail-closed: if masking a span fails, that span's input/output/metadata are dropped.
- Root input never includes contact fields; `user_id` is the store id, not a person.
- Langfuse's own telemetry is disabled (`TELEMETRY_ENABLED=false`); the self-hosted stack keeps all data on this Mac.
- Audit (2026-11-21): a traced chat run with requester name and phone → neither appears anywhere in the trace.
- Not masked: personal names written inside free-text descriptions or ticket-history notes (no NER in the POC).

## 4. Running it

```bash
./scripts/langfuse_local.sh init
```

```bash
./scripts/langfuse_local.sh up
```

- `init` (once) generates all secrets into `infra/langfuse/.env` (git-ignored, mode 600) and a project API key pair
  via headless initialization, and writes `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` into the
  app's `.env`.
- `up` starts the official Langfuse docker compose (`infra/langfuse/docker-compose.yml`, unmodified) plus
  `docker-compose.override.yml` (Postgres/Redis/ClickHouse not exposed on host ports). About 2.6 GB RAM.
- UI: http://localhost:3000 — login printed by `./scripts/langfuse_local.sh login` (org ServeWell, project ResolveIQ).
- `status`, `down` (data kept in Docker volumes), `reset` (deletes all traces and scores, keeps login and API keys).

Tracing switches on automatically when the keys are set (`observability.langfuse: auto`). Turn it off with
`observability.langfuse: off` or `LANGFUSE_TRACING_ENABLED=false` (the test suite does this).
Environment: `observability.langfuse_environment` (default `development`), overridden by
`LANGFUSE_TRACING_ENVIRONMENT`; eval runs use `sdk-experiment` (experiments) or `evaluation` (no dataset).

**Your Langfuse Cloud project** (US) keys are kept in `.env` as `LANGFUSE_CLOUD_*`. To send traces to Cloud instead,
copy those three values into `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`.

## 5. Evaluations: dataset + experiments

`evals/run_eval.py` turns every eval run into a Langfuse **experiment** (SDK `run_experiment`):

- **Dataset** `servewell-tickets` (`evals.langfuse_dataset`): one item per labeled or chaos ticket (256), id
  `servewell-tickets-<ticket_id>`; input = the ticket, expected output = the labels (route, should_escalate, relevant
  KB docs, resolution summary, expected action) or the chaos expectation; metadata = category, split, chaos type.
  Created on the first run, reused afterwards.
- **Experiment run** `<timestamp> · <split> · openai`: one trace per ticket (environment `sdk-experiment`) holding the
  `handle-ticket` agent run, `judge-resolution`, and `ragas-metrics` with one `ragas-llm` generation per RAGAS call
  (model, tokens, cost). Run-level scores `kpi-routing-accuracy`, `kpi-faithfulness`, … carry the target in the comment.
- **Per-ticket scores** (0/1 or 0..1): `route-correct`, `escalation-correct`, `task-completed`, `doc-hit`,
  `doc-recall`, `mrr`, `grounded-step-rate`, `escalation-package-completeness`, `chaos-pass`, `judge-score` (1–5),
  `faithfulness`, `answer-relevancy`, `context-precision`, `context-recall`, `answer-correctness`, `latency-s`.

Compare two runs: Datasets → servewell-tickets → select both experiments → Compare.

Note (Langfuse 4.83 self-hosted): observations are stored in ClickHouse `events_core`; the public
`/api/public/observations` endpoint returned nothing for these traces, so cost analysis was done in ClickHouse.

## 6. Useful views to set up in the UI

- Traces filtered by `level = WARNING` → tickets where a guardrail fired or an LLM call failed.
- Traces filtered by metadata `decided_by = safe_default` → tickets where no LLM was available.
- Scores: `human-approval` (approval rate of agent proposals), `route-correct` (eval accuracy) over time.
- Sessions → a chat conversation with its approval in sequence.
- Users → incidents and LLM cost per store.

## 7. What the trace audit found (and fixed)

| Finding (from fetched traces) | Fix |
|---|---|
| Groq `gpt-oss` with `function_calling` mis-named tools / emitted invalid JSON → triage and routing fell back to safe defaults | Groq `structured_output_method: json_schema` |
| Groq `json_validate_failed` treated as provider outage (no retry) | classified as schema failure → retried |
| ~9 LangChain plumbing spans per LLM call; generations named `ChatGroq` | model-level CallbackHandler + task-named generations |
| PII masker turned ISO dates into `[PHONE]` (also in the SQLite audit log) | tighter phone regex + unit test |
| Guardrail checks had no input; retriever input lacked the query | inputs record what was checked / the real query and filter |
| Reasoning of gpt-oss models not captured | `reasoning_format="parsed"` → reasoning on each generation |
| Free-text chat tickets had `user_id = unknown-store` | store resolved from asset/store id in the message |

Known gaps / next steps: OpenAI generations are not yet verified (model names still placeholders); Groq models have
no price in Langfuse's model table (cost shows 0 — correct for the free tier); prompt management / prompt-to-trace
linking not used yet; no LLM-as-judge configured inside Langfuse (evals run in the harness and post scores).
