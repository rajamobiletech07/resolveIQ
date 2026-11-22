# ServeWell ResolveIQ

Agentic **L1 IT-support copilot** for ServeWell Hospitality, built for the phData Applied AI Solutions Architect
challenge. It runs end to end on a locally simulated **phData Intelligence Platform**:

**ticket or chat → input guardrails → triage (LLM) → enrichment (asset, store, SLA, known bugs, history) → hybrid
RAG over runbooks → SOP rules + LLM routing → grounded step-by-step guidance or an SOP-complete L2 package →
output guardrails → human approval → ITSM write-back + requester reply → full audit trail.**

- Pilot scope: **printer incidents** (Printers + POS/Printer Integration) get full guided resolution; every other
  category is still triaged, enriched, routed and safely escalated.
- LLMs: **OpenAI primary**, **Groq free tier fallback**, offline **mock** for tests and key-less demos.
- Stack: LangGraph · LangChain (OpenAI, Groq) · Pydantic · Qdrant (hybrid dense + BM25) · fastembed · DuckDB ·
  SQLite · Langfuse (self-hosted tracing) · Streamlit · pytest.

## Quick start

```bash
uv sync
```

```bash
uv run main.py ingest
```

```bash
uv run streamlit run app/Home.py
```

Then open http://localhost:8501, pick **mock** in the sidebar (works without keys) and try the prepared test messages
on the 💬 Chat page.

**To use real models:** put `OPENAI_API_KEY` and `GROQ_API_KEY` in `.env` and the OpenAI model names in
`config/settings.yaml` (placeholders are marked `TODO(you)`), then run `uv run python scripts/bench_llm.py`.

## Documentation

| Doc | For |
|---|---|
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | setup, keys, running, demo script, panel test day, troubleshooting |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | design, agents, RAG, decision logic, autonomy line, scale-up |
| [docs/TECHNICAL.md](docs/TECHNICAL.md) | modules, API, state, guardrails, evals, config reference, limitations |
| [docs/TEST_MESSAGES.md](docs/TEST_MESSAGES.md) | chat messages and tickets that exercise every feature |
| [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md) | Langfuse tracing: trace design, masking, running the local Langfuse |

## Common commands

```bash
uv run pytest -q
```

```bash
uv run main.py run INC-00068 --provider mock
```

```bash
uv run python evals/run_eval.py --split dev --limit 30
```

```bash
uv run python scripts/run_batch.py path/to/unseen_tickets/
```
