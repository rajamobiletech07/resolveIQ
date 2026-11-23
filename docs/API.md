# ResolveIQ REST API

A thin FastAPI layer (`src/resolveiq/api/`) over the engine, ITSM, audit, memory and eval code. It exists so the React frontend (`../../resolveIQfrontend`) — or any other client, such as an ITSM webhook —
can drive the agent over HTTP.

```bash
uv run main.py api                 # http://127.0.0.1:8000 · Swagger UI at /docs · OpenAPI at /openapi.json
```

```bash
uv run main.py api --host 0.0.0.0 --port 8000
```

Startup loads the dataset, KB index and embedding models once (~20 s on first start). Set
`RESOLVEIQ_API_LAZY_LOAD=1` to skip the warm-up (the first request pays it instead).

## Endpoints

| Method & path | Purpose |
|---|---|
| `GET /api/health` | liveness |
| `GET /api/status?provider=` | LLM provider readiness, tracing, KB, dataset counts, category scope, storage locations (DuckDB, Qdrant, SQLite), eval models, memory settings, pending approvals |
| `GET /api/test-messages` | the prepared chat test messages (T01–T16) |
| `POST /api/chat` | run a chat message. Body: `message`, `session_id`, `previous_text` (conversation so far when the agent asked questions), `store_id`, `asset_id`, `requester`, `provider`. Returns the run plus `pending_text` (send it back as `previous_text` with the answer) |
| `POST /api/tickets/run` | run a ticket JSON. Body: `ticket`, `hitl_mode` (`interactive` / `auto_approve` / `auto_reject`), `provider` |
| `GET /api/runs/{thread_id}` | current state of a run (used to poll a run waiting for approval) |
| `POST /api/runs/{thread_id}/resume` | human decision: `approved`, `reviewer`, `note`, `session_id`. 409 if the run is not waiting |
| `POST /api/batch` → `GET /api/batch/{job_id}` | background batch of up to 200 tickets (`auto_reject` default); poll for progress and rows |
| `GET /api/dataset/tickets?category=&kind=all\|labeled\|chaos` | dataset ticket list |
| `GET /api/dataset/tickets/{id}` | one dataset ticket plus its ground-truth label (label is never sent to the agent) |
| `GET /api/approvals?status=pending\|all` | HITL queue / decision history |
| `GET /api/itsm/{tickets\|comments\|notifications\|automation_runs}` | simulated ITSM write-backs |
| `GET /api/audit/runs`, `GET /api/audit/events?run_id=` | audit log (PII-masked) with latency / fallback / cost summary |
| `GET /api/memory/stores`, `GET /api/memory/{store}` | long-term store memory (facts + episodes) |
| `DELETE /api/memory/{store}/{facts\|episodes}/{key}`, `DELETE /api/memory/{store}` | delete one entry / forget a store |
| `GET /api/evals/reports`, `GET /api/evals/reports/{name}` | eval reports (metrics, targets, per-ticket results). Read-only: evals still run from the CLI |

Run responses (`chat`, `tickets/run`, `runs/*`) share one shape: `thread_id`, `status` (`completed` /
`awaiting_approval`), `route`, `proposed_route`, `confidence`, `priority_original`, `priority`, `category`,
`decided_by`, `requester_message`, `interrupt` (reasons + proposal while waiting), `decision`, `trace_url`
(Langfuse) and the full agent `state`.

## Design notes and POC limits

- **Provider per request:** `provider` (`openai` / `groq` / `mock`) picks the engine; omitted = `llm.provider` in
  `config/settings.yaml`. Engines share one set of platform services.
- **Runs are serialised** (one agent run at a time, `RUN_LOCK`): the simulated platform's DuckDB connection and
  SQLite checkpointer are shared and not safe for concurrent graph runs. Reads do not wait. Production: run the
  agent behind a queue with workers, and Postgres for the checkpointer and ITSM.
- **Batch jobs live in memory**: a restart forgets job progress (the runs themselves are in the audit log / ITSM).
- **No authentication.** The React app's Store staff / L1 agent switch is a view, not access control. Production:
  put the API behind the platform's SSO gateway and check the reviewer's role on `resume` and memory deletes.
- **CORS:** `RESOLVEIQ_CORS_ORIGINS` (comma-separated); default allows the Vite dev server. Not needed when the
  frontend is served from the same origin (Vite proxy in dev, nginx in production).
- Errors return `{"detail": "..."}` (422 validation, 404 not found, 409 wrong state, 500 unexpected — no stack traces).

Tests: `tests/test_api.py` (mock provider, temp databases).
