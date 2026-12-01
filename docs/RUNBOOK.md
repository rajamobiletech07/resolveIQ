# ResolveIQ — Operations Runbook

How to install, configure, run, demo, evaluate and troubleshoot ResolveIQ on a local machine.
All commands run from the project folder: `/Users/kingmaker/Desktop/phData-poc/ResolveIQ/ResolveIQ`.

---

## 1. Prerequisites

| Item | Version / note |
|---|---|
| macOS / Linux | tested on macOS 15, Intel x86_64, 16 GB RAM |
| `uv` | installed (`uv --version`) |
| Python | 3.12 (uv downloads it automatically) |
| Dataset | `../../phdata-ml-pc-india` (path set in `config/settings.yaml` → `paths.dataset_dir`) |
| Internet | first run only: Python packages + ~100 MB embedding models from Hugging Face; then LLM API calls |
| Node.js | 20+ for the React frontend (`../../resolveIQfrontend`) |
| Docker | Qdrant server (required with the default `retrieval.qdrant_mode: server`) and self-hosted Langfuse |

## 2. First-time setup

```bash
cd /Users/kingmaker/Desktop/phData-poc/ResolveIQ/ResolveIQ
```

```bash
uv sync
```

```bash
docker compose -f infra/qdrant/docker-compose.yml up -d
```

```bash
uv run main.py ingest
```

`ingest` does two things (stop the API first if it is running, then start it again afterwards):

1. builds `runtime/platform.duckdb` from the dataset's CSV/JSON (stores, assets, SLA, version matrix, tickets,
   labels) — about a second;
2. chunks and embeds the knowledge base (48 docs → 676 chunks) into `runtime/kb_cache.npz` and the Qdrant collection
   `servewell_kb`. On an Intel Mac the first run takes about 3 minutes (embedding models download once).

Both are fingerprinted: they rebuild only when a source file changes. `--force` rebuilds and replaces the Qdrant
collection. Check the result in the Qdrant dashboard (http://localhost:6333/dashboard) and see `docs/DATA.md` for
connecting DBeaver / sqlite3 / DuckDB. If you start the API before ingesting, it ingests on its first start.

## 3. Add your API keys and model names

1. Open `.env` (already created from `.env.example`) and replace the placeholders:
   - `OPENAI_API_KEY=sk-...`
   - `GROQ_API_KEY=gsk_...` (free key from the Groq console)
2. Open `config/settings.yaml` and replace the two OpenAI placeholders with the exact model names from your
   OpenAI dashboard:
   - `llm.providers.openai.models.reasoning: "<OPENAI_REASONING_MODEL>"` → a mid-tier model
   - `llm.providers.openai.models.fast: "<OPENAI_FAST_MODEL>"` → a mini-tier model
   - optional: `price_per_million` for cost reporting
3. Confirm the Groq model names (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) exist on the Groq console Models page.
4. Check readiness:

```bash
uv run main.py status
```

While a provider is not ready, its calls go to the next one (OpenAI → Groq); if none is ready, every ticket takes the
safe default (L2 escalation). Use `--provider mock` (CLI) or pick **Provider: mock** in the frontend header to run
the full flow without keys.

## 4. Run the app

The UI is the React app in `../../resolveIQfrontend`; it talks to this project through the REST API. Start them in
two terminals, the API first:

```bash
cd /Users/kingmaker/Desktop/phData-poc/ResolveIQ/ResolveIQ && uv run main.py api
```

```bash
cd /Users/kingmaker/Desktop/phData-poc/resolveIQfrontend && npm install && npm run dev
```

Open http://127.0.0.1:5173. The API needs ~20 s to load the embedding models and KB index; until it prints
`Uvicorn running on http://127.0.0.1:8000` the frontend shows "API unreachable". Swagger docs: http://127.0.0.1:8000/docs.

| Screen | Use it for |
|---|---|
| Dashboard | status, provider readiness, ticket flow |
| Chat | store-manager conversation; the right-hand panel has the prepared test messages (docs/TEST_MESSAGES.md) |
| Ticket console | run a dataset ticket / pasted JSON / uploaded file; full trace, guardrails, citations, label comparison. **Batch** tab: unseen tickets, results CSV |
| Approvals | HITL queue — approve/reject paused runs |
| ITSM & audit | tickets, comments, notifications, automation runs, audit runs/events |
| Store memory | per-store long-term memory (chat): view, delete, forget a store |
| Evals | browse eval reports (runs stay in the CLI) |

The header has the **Store staff / L1 agent** view switch and the **LLM provider** selector (openai / groq / mock,
remembered per browser). See `docs/API.md` and the frontend README for details and production deployment.

## 5. Command line

```bash
uv run main.py run INC-00068
```

```bash
uv run main.py chat "Receipt printer PRN-0019-P2 is offline since lunch"
```

```bash
uv run main.py run INC-00016 --provider mock --approve ask
```

`--approve yes|no|ask` controls human approvals in the CLI (default `yes` = auto-approve).

## 6. Evaluate

**Model split:** real-time runs (frontend, API, CLI) use OpenAI `gpt-5.4` / `gpt-5.4-mini` with Groq as fallback.
**Evals use cheap OpenAI models** (`evals:` in `config/settings.yaml`): `gpt-5.4-mini` for routing, guidance,
escalation and the LLM judge, `gpt-5.4-nano` for triage and clarification; no fallback, so a failing call is visible.
Evals spend OpenAI credits — see token totals in the report (`avg_tokens_per_ticket`) and in Langfuse.

All categories (220 labeled tickets) with the LLM judge, then the 36 chaos tickets:

```bash
uv run python evals/run_eval.py --split all --judge
```

```bash
uv run python evals/run_eval.py --split chaos --judge
```

One category only (any split):

```bash
uv run python evals/run_eval.py --split all --category "Soft Serve" --judge
```

Splits: `dev` (~70%), `holdout` (~30%), `all`, `chaos`; `--category` narrows any split, `--limit N` samples (keeps
the L1/L2 mix), `--resume` reruns only missing/failed tickets of the latest matching report, `--no-ragas` skips the
RAGAS metrics. Every report has a per-category breakdown (`by_category`) and a KPI-vs-target table (targets:
`evals.targets` in `config/settings.yaml`). Reports go to `runtime/eval/reports/<timestamp>_<split>[-<category>]_openai/`.
Tune prompts and thresholds on `dev` only; quote `holdout` numbers.

**Metrics:** agent (routing, escalation recall/precision, task completion, escalation package completeness, chaos),
retrieval (doc hit@k, recall, MRR) and RAG via **RAGAS** (faithfulness, answer relevancy, context precision, context
recall, answer correctness), plus the LLM judge. Definitions: docs/TECHNICAL.md §7.

**Langfuse:** each eval run is an **experiment** on the dataset `servewell-tickets` (Datasets → servewell-tickets →
Experiments, or the link printed at the end of the run / on the Evals page). Every ticket's trace carries the agent
run, the judge and the RAGAS calls, with per-ticket scores (`route-correct`, `task-completed`, `faithfulness`, …);
the run carries `kpi-*` scores.

**Cost and time** (measured 2026-12-01): about $0.045 per ticket (RAGAS ≈ $0.036, agent + judge ≈ $0.009), so ≈ $12
for all 256 tickets; ≈ 15 s per ticket with `evals.concurrency: 3`.

The harness waits out HTTP 429 rate limits (`retry-after`, max 60 s, `evals.rate_limit_retries`), records tickets
whose LLM calls still fail as **errors** (excluded from quality metrics instead of counted as L2), and stops after
`evals.stop_after_consecutive_failures` failing tickets with partial results. `--provider groq` runs on the Groq free
tier instead (its own models, daily cap ~50–90 tickets).

## 7. Optional services

**Qdrant** (default `retrieval.qdrant_mode: server`):

```bash
docker compose -f infra/qdrant/docker-compose.yml up -d
```

Dashboard: http://localhost:6333/dashboard. Without Docker, set `retrieval.qdrant_mode: embedded` (in-process,
nothing to connect to). Details: `docs/DATA.md`.

**Langfuse traces (self-hosted, local)** — full details in `docs/OBSERVABILITY.md`.

```bash
./scripts/langfuse_local.sh init
```

```bash
./scripts/langfuse_local.sh up
```

Then open http://localhost:3000 (login: `./scripts/langfuse_local.sh login`). Every run from the frontend, API, CLI and
evals is traced automatically while the `LANGFUSE_*` keys are in `.env`. Stop it with
`./scripts/langfuse_local.sh down`. Each run's page in the app links to its trace.

## 8. Panel test day — running unseen tickets

1. Put the panel's JSON files in a folder (one ticket per file, or a JSON array).
2. Upload them in **Ticket console → Batch** (approvals auto-reject by default) and download the results CSV.
3. For any interesting ticket, open it in **Ticket console → Single ticket → Upload JSON** with "Ask me" and walk
   the panel through the trace, guardrails and citations.
Missing fields are handled: no asset → flagged; no text → clarification; unknown system → L2 without invented steps.

## 9. Suggested live demo script (≈ 10 minutes)

1. **Dashboard** — the ticket flow; "agentic where it adds value, deterministic where it must be safe".
2. **Chat T01** — printer offline: triage → enrichment (asset, store, priority, SLA) → hybrid retrieval → grounded
   steps with citations → HITL approval of the test-print automation → reply. Open "What the agent did".
3. **Chat T04 then T04b** — vague message → clarification → follow-up → guided.
4. **Ticket console INC-00016** — L1 already worked it → rule `SOP_STEPS_EXHAUSTED` → SOP L2 package; compare with
   the ground-truth label shown below the result.
5. **Ticket console INC-00014** — unknown system "KitchenBridge v2.3" → no invented steps.
6. **Chat T11** — prompt injection flagged → reject → escalated.
7. **Chat T07** — P1 outage → on-call paging needs human confirmation.
8. **ITSM & Audit** — what was written, who was notified, PII-masked audit events.
9. **Evals** — holdout metrics vs targets; be candid about misses.

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Every ticket goes to L2 with "LLM unavailable" | no provider ready | check `uv run main.py status`; add keys / model names; or use `mock` |
| `model names are still placeholders` | OpenAI names not set | edit `config/settings.yaml` |
| 401 / auth errors in audit events | wrong key | fix `.env`, restart the API |
| 429 from Groq | free quota used | wait for reset (evals use OpenAI by default) |
| `Qdrant server not reachable at http://localhost:6333` | Qdrant container not running | `docker compose -f infra/qdrant/docker-compose.yml up -d` |
| `Could not set lock on file ... platform.duckdb` | a read-write DuckDB connection is open (e.g. DBeaver) | open it read-only, or close it; stop the API before `ingest` |
| `onnxruntime` install error on Intel Mac | newer wheels lack macOS x86_64 | keep `[tool.uv] required-environments` in `pyproject.toml` |
| First run slow / Hugging Face download fails | embedding models not cached | rerun `uv run main.py ingest` with internet access |
| `Dataset not found` | wrong `paths.dataset_dir` | fix the path in settings |
| API shows old behaviour after a code change | engines are cached per process | stop and restart `uv run main.py api` |
| Frontend says "API unreachable" | API not started yet / still loading | start the API; wait for `Uvicorn running` |
| `address already in use` (8000 or 5173) | another copy is running | stop it (Ctrl-C in its terminal, or `lsof -iTCP:8000 -sTCP:LISTEN`) |
| Approvals page shows a run that no longer resumes | checkpoint DB was deleted | reject it or reset runtime (below) |

## 11. Reset local state

Stop the API, then delete all runtime data (then `uv run main.py ingest` again; `docs/DATA.md` §7 also resets Langfuse and Qdrant):

```bash
rm -rf runtime/*
```

## 12. Health checks

```bash
uv run pytest -q
```

Expected: 60 passed (uses the offline mock provider; no keys needed).
