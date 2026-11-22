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
| Docker | optional (Qdrant server mode only) |

## 2. First-time setup

```bash
cd /Users/kingmaker/Desktop/phData-poc/ResolveIQ/ResolveIQ
```

```bash
uv sync
```

```bash
uv run main.py ingest
```

`ingest` chunks and embeds the knowledge base (48 docs → 676 chunks). On an Intel Mac it takes about 3 minutes once;
the result is cached in `runtime/kb_cache.npz` and rebuilt automatically only when a KB file changes.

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

```bash
uv run python scripts/bench_llm.py
```

`bench_llm.py` calls each provider once per tier (latency, schema validity) and forces a fallback to prove the
OpenAI → Groq hand-over. While a provider is not ready, its calls go to the next one; if none is ready, every ticket
takes the safe default (L2 escalation). Use `--provider mock` (CLI) or pick **mock** in the UI sidebar to run the
full flow without keys.

## 4. Run the app

```bash
uv run streamlit run app/Home.py
```

Open http://localhost:8501. The first page load takes ~20 s (embedding models + in-memory Qdrant). If `uv run`
hangs when launched from another tool, call the venv binary directly:

```bash
.venv/bin/streamlit run app/Home.py
```

| Page | Use it for |
|---|---|
| Home | status, flow diagram, rebuild KB |
| 💬 Chat | store-manager conversation; sidebar has the prepared test messages (docs/TEST_MESSAGES.md) |
| 🎫 Ticket Runner | run a dataset ticket / pasted JSON / uploaded file; full trace, guardrails, citations, label comparison |
| ✅ Approvals | HITL queue — approve/reject paused runs |
| 🗂️ ITSM & Audit | tickets, comments, notifications, automation runs, audit runs/events |
| 📊 Evals | run evaluations and browse reports |
| 📦 Batch | upload unseen tickets, download results CSV |

The sidebar **LLM provider** selector switches between openai / groq / mock for the current browser session.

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

**Model split:** real-time runs (app, CLI, batch) use OpenAI `gpt-5.4` / `gpt-5.4-mini` with Groq as fallback.
**Evals run on the Groq free tier only** (`evals:` in `config/settings.yaml`: provider `groq`, no fallback), so they
never spend OpenAI credits.

Daily plan (pilot with LLM-as-judge, chaos, 20-ticket holdout sample — about 90 tickets, fits the free tier):

```bash
./evals/run_eval_plan.sh
```

Single runs:

```bash
uv run python evals/run_eval.py --split pilot --judge
```

```bash
uv run python evals/run_eval.py --split holdout --limit 20
```

Splits: `dev`, `holdout`, `all`, `pilot`, `chaos`. Reports go to `runtime/eval/reports/` (and scores to Langfuse,
environment `evaluation`). Tune prompts and thresholds on `dev` only; quote `holdout` numbers in the presentation.

Groq free-tier limits (from the API's rate-limit headers): 1,000 requests/day and **8,000 tokens/minute per model**;
the daily token cap (reported ~200K/model, not shown in headers) allows roughly 50–90 tickets per day. The harness
waits out per-minute limits (`retry-after`, max 60 s, `evals.rate_limit_retries`), records tickets whose LLM calls
still fail as **errors** (excluded from quality metrics instead of counted as L2), and stops after
`evals.stop_after_consecutive_failures` failing tickets (daily quota exhausted) with partial results.
`--provider openai` runs an eval on OpenAI instead (spends credits).

## 7. Optional services

**Qdrant server mode**

```bash
docker compose up -d qdrant
```

Then set `retrieval.qdrant_mode: server` in `config/settings.yaml`. (Not exercised in this build; embedded mode is the
default and needs no Docker. If the client warns about a version mismatch, use a matching `qdrant/qdrant` image tag.)

**Langfuse traces (self-hosted, local)** — full details in `docs/OBSERVABILITY.md`.

```bash
./scripts/langfuse_local.sh init
```

```bash
./scripts/langfuse_local.sh up
```

Then open http://localhost:3000 (login: `./scripts/langfuse_local.sh login`). Every run in the app, CLI, batch and
evals is traced automatically while the `LANGFUSE_*` keys are in `.env`. Stop it with
`./scripts/langfuse_local.sh down`. Each run's page in the app links to its trace.

## 8. Panel test day — running unseen tickets

1. Put the panel's JSON files in a folder (one ticket per file, or a JSON array).
2. Either upload them on the **📦 Batch** page, or:

```bash
uv run python scripts/run_batch.py /path/to/panel_tickets --out runtime/panel_results.csv
```

3. For any interesting ticket, open it in **🎫 Ticket Runner → Upload JSON** with HITL `interactive` and walk the
   panel through the trace, guardrails and citations.
Missing fields are handled: no asset → flagged; no text → clarification; unknown system → L2 without invented steps.

## 9. Suggested live demo script (≈ 10 minutes)

1. **Home** — the flow diagram; "agentic where it adds value, deterministic where it must be safe".
2. **Chat T01** — printer offline: triage → enrichment (asset, store, priority, SLA) → hybrid retrieval → grounded
   steps with citations → HITL approval of the test-print automation → reply. Open "What the agent did".
3. **Chat T04 then T04b** — vague message → clarification → follow-up → guided.
4. **Ticket Runner INC-00016** — L1 already worked it → rule `SOP_STEPS_EXHAUSTED` → SOP L2 package; compare with
   the ground-truth label shown below the result.
5. **Ticket Runner INC-00014** — unknown system "KitchenBridge v2.3" → no invented steps.
6. **Chat T11** — prompt injection flagged → reject → escalated.
7. **Chat T07** — P1 outage → on-call paging needs human confirmation.
8. **ITSM & Audit** — what was written, who was notified, PII-masked audit events.
9. **Evals** — holdout metrics vs targets; be candid about misses.

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Every ticket goes to L2 with "LLM unavailable" | no provider ready | check `uv run main.py status`; add keys / model names; or use `mock` |
| `model names are still placeholders` | OpenAI names not set | edit `config/settings.yaml` |
| 401 / auth errors in audit events | wrong key | fix `.env`, restart the app |
| 429 from Groq | free quota used | wait for reset; don't run evals on Groq |
| `onnxruntime` install error on Intel Mac | newer wheels lack macOS x86_64 | keep `[tool.uv] required-environments` in `pyproject.toml` |
| First run slow / Hugging Face download fails | embedding models not cached | rerun `uv run main.py ingest` with internet access |
| `Dataset not found` | wrong `paths.dataset_dir` | fix the path in settings |
| Streamlit shows old behaviour after code change | cached engine | stop and restart the app |
| Approvals page shows a run that no longer resumes | checkpoint DB was deleted | reject it or reset runtime (below) |

## 11. Reset local state

Stop the app, then delete the runtime databases (the KB cache can stay):

```bash
rm -f runtime/audit.db runtime/itsm.db runtime/checkpoints.db && rm -rf runtime/eval
```

## 12. Health checks

```bash
uv run pytest -q
```

Expected: 41 passed (uses the offline mock provider; no keys needed).
