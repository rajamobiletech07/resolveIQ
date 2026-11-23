# ServeWell ResolveIQ

Agentic **L1 IT-support copilot** for ServeWell Hospitality, built for the phData Applied AI Solutions Architect
challenge. It runs end to end on a locally simulated **phData Intelligence Platform**:

**ticket or chat → input guardrails → triage (LLM) → enrichment (asset, store, SLA, known bugs, history) → hybrid
RAG over runbooks → SOP rules + LLM routing → grounded step-by-step guidance or an SOP-complete L2 package →
output guardrails → human approval → ITSM write-back + requester reply → full audit trail.**

- Scope: **all six categories** (POS, Printers, Wi-Fi / Network, Soft Serve, Online Orders, Kiosks) get full guided
  resolution, each with runbooks and at least one pre-approved (simulated) automation.
- LLMs: **OpenAI primary** (`gpt-5.4` / `gpt-5.4-mini`), **Groq free tier fallback**, offline **mock** for tests and
  key-less demos. **Evals** run on cheap OpenAI models (`gpt-5.4-mini` / `gpt-5.4-nano`).
- Stack: LangGraph · LangChain (OpenAI, Groq) · Pydantic · Qdrant (hybrid dense + BM25) · fastembed · DuckDB ·
  SQLite · Langfuse (self-hosted tracing) · FastAPI · pytest. UI: React app in `../../resolveIQfrontend`.

## Quick start

```bash
uv sync
```

```bash
docker compose -f infra/qdrant/docker-compose.yml up -d
```

```bash
uv run main.py ingest
```

`ingest` builds `runtime/platform.duckdb` (structured data) and embeds the knowledge base into the Qdrant server
(dashboard: http://localhost:6333/dashboard). [docs/DATA.md](docs/DATA.md) explains every store and how to open it.

```bash
uv run main.py api
```

In a second terminal, start the React frontend:

```bash
cd ../../resolveIQfrontend && npm install && npm run dev
```

Then open http://127.0.0.1:5173, pick **Provider: mock** in the header (works without keys) and try the prepared
test messages on the Chat screen.

**To use real models:** put `OPENAI_API_KEY` and `GROQ_API_KEY` in `.env` and the OpenAI model names in
`config/settings.yaml`, then check readiness with `uv run main.py status`.

## Documentation

| Doc | For |
|---|---|
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | setup, keys, running, demo script, panel test day, troubleshooting |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | design, agents, RAG, decision logic, autonomy line, scale-up |
| [docs/TECHNICAL.md](docs/TECHNICAL.md) | modules, API, state, guardrails, evals, config reference, limitations |
| [docs/TEST_MESSAGES.md](docs/TEST_MESSAGES.md) | chat messages and tickets that exercise every feature |
| [docs/MEMORY.md](docs/MEMORY.md) | long-term per-store memory: episodic + semantic, repeat-issue rule, Store memory screen |
| [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md) | Langfuse tracing: trace design, masking, running the local Langfuse |
| [docs/DATA.md](docs/DATA.md) | data stores (DuckDB, SQLite, Qdrant, Langfuse), data flow, logs, how to connect and query |
| [docs/API.md](docs/API.md) | REST API (FastAPI) used by the React frontend `../../resolveIQfrontend` |
| [docs/EVAL_RESULTS.md](docs/EVAL_RESULTS.md) | latest eval numbers and what was fixed |

## Common commands

```bash
uv run pytest -q
```

```bash
uv run main.py run INC-00068 --provider mock
```

```bash
uv run python evals/run_eval.py --split all --judge
```

```bash
uv run main.py api
```

Unseen tickets (e.g. the panel's test cases) run from the frontend: **Ticket console → Batch**.
