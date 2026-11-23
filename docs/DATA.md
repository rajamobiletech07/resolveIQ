# ResolveIQ — Data stores, data flow and logs

Where every piece of data lives, how it gets there, and how to open it yourself.
All paths are relative to `/Users/kingmaker/Desktop/phData-poc/ResolveIQ/ResolveIQ`.

## 1. The stores at a glance

| Store | Engine | File / URL | What is in it | Written by | Open it with |
|---|---|---|---|---|---|
| **Platform data** ("semantic layer") | DuckDB | `runtime/platform.duckdb` | stores, assets, SLA matrix, version matrix (known bugs), tickets, labels, train index | `main.py ingest` (rebuilt when the dataset changes) | DBeaver (read-only), Python `duckdb` |
| **Knowledge base vectors** | Qdrant 1.20 (Docker) | http://localhost:6333 · collection `servewell_kb` | 676 chunks of 48 runbooks / FAQ / SOP / spec docs, dense + BM25 vectors | `main.py ingest` | dashboard http://localhost:6333/dashboard, REST |
| KB embedding cache | numpy | `runtime/kb_cache.npz`, `runtime/kb_chunks.json` | the same vectors + chunk metadata (source for the server and for cosine scores) | `main.py ingest` | — |
| **Simulated ITSM** | SQLite | `runtime/itsm.db` | ticket status/route/queue, comments (public reply + internal work note), notifications, automation runs, approvals | every agent run (`act` node) | DBeaver, `sqlite3` |
| **Audit log** | SQLite | `runtime/audit.db` | one row per run + one event per node / LLM call / guardrail / HITL decision (PII-masked) | every agent run | DBeaver, `sqlite3` |
| **Checkpoints** | SQLite (LangGraph) | `runtime/checkpoints.db` | graph state per thread — lets a paused run (approval) resume | every agent run | `sqlite3` (binary blobs) |
| **Store memory** | SQLite + sqlite-vec (LangGraph store) | `runtime/memory.db` | per-store facts (semantic) and past tickets (episodic), 90-day TTL | chat runs only | Store memory screen, `sqlite3` |
| Eval runs | SQLite + CSV | `runtime/eval/{itsm,audit,checkpoints}.db`, `runtime/eval/reports/<run>/` | eval-only copies (never mixed with the demo ITSM) + results.csv / metrics.json / report.md | `evals/run_eval.py` | Evals screen, any CSV tool |
| **Traces & scores** | Langfuse 4 (Docker) | http://localhost:3000 | one trace per run (`handle-ticket`, `resume-ticket`, `judge-resolution`), scores `route-correct`, `judge-score`, `chaos-pass`, `human-approval` | app, API and evals (when `LANGFUSE_*` keys are set) | Langfuse UI |

Source data (read-only, never modified): `../../phdata-ml-pc-india` (`data/*.csv`, `kb/**`, `tickets/train/*.json`,
`labels/train_labels.json`).

## 2. Data flow

**Ingest (once, and whenever the dataset changes):**

```
phdata-ml-pc-india/
  data/*.csv, version-matrix.csv, tickets/*.json, labels  ──► DuckDB  runtime/platform.duckdb   (≈0.3 s)
  kb/**/*.md ──► chunk by heading ──► fastembed (bge-small dense + BM25 sparse) ──► runtime/kb_cache.npz
                                                                                ──► Qdrant collection servewell_kb
```

**One ticket / chat message (API → LangGraph):**

```
React app ──POST /api/chat or /api/tickets/run──► FastAPI ──► ResolveIQ engine (LangGraph, 14 nodes)
  input_guard ─ triage(LLM fast) ─ recall_memory(memory.db) ─ enrich(DuckDB tools) ─ retrieve(Qdrant hybrid)
  ─ router(SOP rules → LLM reasoning) ─ resolve | escalate | clarify | redirect ─ output_guard
  ─ hitl_gate (pause → checkpoints.db + approvals row in itsm.db) ─ act(itsm.db writes) ─ update_memory(memory.db)
every node ──► audit.db events      every node + LLM call ──► Langfuse trace (PII-masked)
```

**Evals:** `evals/run_eval.py` runs the same engine with `hitl_mode=auto_approve`, the eval models
(`gpt-5.4-mini` / `gpt-5.4-nano`) and separate databases under `runtime/eval/`; each ticket's trace gets
environment `evaluation` and its scores in Langfuse; the report lands in `runtime/eval/reports/`.

## 3. DuckDB — `runtime/platform.duckdb`

The app opens the file **read-only**; you can open it read-only at the same time. A read-write connection is
blocked while the API runs (DuckDB allows one writer), and `main.py ingest` swaps in a new file atomically.

| Table | Rows | Columns (all text unless noted) |
|---|---|---|
| `stores` | 120 | store_id, store_name, city, neighborhood, store_type, region_manager, support_phone |
| `assets` | 477 | asset_id, store_id, asset_type, make, model, system_version, serial_number, install_date, last_service_date, warranty_expiry |
| `sla` | 28 | priority, category, first_response_minutes, resolution_target_minutes, escalation_to_l2_minutes |
| `version_matrix` | 21 | system, version, release_date, known_bugs, patch_available, notes |
| `tickets` | 256 | ticket_id, store_id, store_name, date_opened, priority, category, subcategory, status, subject, description, asset_id, system_version, escalation_flag, resolution_notes, tags, related_tickets, history_entries (int), has_resolution (bool). Contact fields are left out. |
| `labels` | 220 | ticket_id, correct_routing, should_escalate, escalation_reason, correct_resolution_summary, expected_agent_action, chaos_correct_behavior, evaluator_notes, relevant_kb_docs |
| `train_index` | 256 | ticket_id, store_id, date_opened, priority, category, subcategory, status, chaos_type, escalation_flag, filename |
| `_meta` | 3 | key, value — `fingerprint` (of the source files), `built_at`, `dataset_dir` |

**DBeaver:** Database → New Database Connection → **DuckDB** → Path: the full path of `runtime/platform.duckdb` →
Driver properties: `access_mode` = `READ_ONLY` (or tick *Read-only connection* on the General page) → Finish.

**Python** (no extra install):

```bash
uv run python -c "import duckdb; c=duckdb.connect('runtime/platform.duckdb', read_only=True); print(c.sql('select category, count(*) n from tickets group by 1 order by 2 desc'))"
```

Useful queries:

```sql
-- tickets and labeled routing per category
SELECT t.category, count(*) AS tickets, count(l.ticket_id) AS labeled,
       sum(l.correct_routing = 'l1_guided') AS l1, sum(l.correct_routing = 'l2_escalation') AS l2
FROM tickets t LEFT JOIN labels l USING (ticket_id) GROUP BY 1 ORDER BY 2 DESC;

-- assets whose firmware has a known bug
SELECT a.asset_id, a.store_id, a.system_version, v.known_bugs
FROM assets a JOIN version_matrix v ON a.system_version = v.system || ' ' || v.version
WHERE v.known_bugs <> 'None known';

-- SLA for a category
SELECT * FROM sla WHERE category = 'Soft Serve' ORDER BY priority;

-- chaos tickets
SELECT ticket_id, category, chaos_type FROM train_index WHERE chaos_type <> '' ORDER BY chaos_type;
```

## 4. SQLite — `runtime/*.db`

Open with DBeaver (New connection → SQLite → the file) or the built-in CLI:

```bash
sqlite3 -header -column runtime/itsm.db "select ticket_id, category, priority, status, route, assigned_queue from tickets order by updated_at desc limit 10"
```

| File | Tables |
|---|---|
| `itsm.db` | `tickets` (ticket_id, store_id, subject, category, subcategory, priority, status, route, assigned_queue, confidence, last_run_id, updated_at, payload) · `comments` (ticket_id, ts, author, visibility public/internal, body) · `notifications` (ts, ticket_id, recipient, subject, body) · `automation_runs` (ts, ticket_id, automation_id, approved_by, status, result) · `approvals` (thread_id, ticket_id, created_at, reasons, proposal, status pending/approved/rejected, decided_at, reviewer, note) |
| `audit.db` | `runs` (run_id, ticket_id, started_at, finished_at, route, proposed_route, confidence, priority, category, status, duration_ms, tokens_in, tokens_out, cost_usd, providers, fallback_used, guardrails_failed, source, summary) · `events` (ts, run_id, ticket_id, node, kind node/llm/tool/guardrail/hitl/error, status, duration_ms, provider, model, tokens_in, tokens_out, cost_usd, payload — PII-masked) |
| `checkpoints.db` | LangGraph `checkpoints`, `writes` (serialized graph state; inspect through the API `GET /api/runs/{thread_id}`) |
| `memory.db` | LangGraph `store` (prefix `stores.<store_id>.facts` / `.episodes`, key, value JSON, expires_at) · `store_vectors` (embeddings for semantic search) |

Useful queries:

```sql
-- audit: runs per route and provider, with latency
SELECT route, providers, count(*) runs, round(avg(duration_ms)/1000, 1) avg_s FROM runs GROUP BY 1, 2;

-- audit: what happened in one run, in order
SELECT ts, node, kind, status, provider, model, tokens_in, tokens_out FROM events WHERE run_id = 'run-…' ORDER BY id;

-- itsm: the reply the store received vs the internal work note
SELECT ts, visibility, substr(body, 1, 120) FROM comments WHERE ticket_id = 'CHAT-…' ORDER BY id;

-- memory: everything remembered about one store
SELECT prefix, key, json_extract(value, '$.text') fact, json_extract(value, '$.summary') episode, expires_at
FROM store WHERE prefix LIKE 'stores.SW-0019.%';
```

## 5. Qdrant — http://localhost:6333

```bash
docker compose -f infra/qdrant/docker-compose.yml up -d
```

- **Dashboard:** http://localhost:6333/dashboard → Collections → `servewell_kb` → Points (payloads), Info
  (vector config), and a search console.
- **Collection layout:** named dense vector `dense` (384-d, cosine, `BAAI/bge-small-en-v1.5`) + sparse vector `bm25`
  (`Qdrant/bm25`, IDF modifier). Search = both prefetches (25 each) fused with RRF, top 6, filtered by category.
- **Payload per point:** chunk_id (`runbooks/printer-offline.md#immediate-steps`), doc_path, doc_type
  (runbook/faq/sop/spec), title, section, categories[], systems[], text, fingerprint (of the KB build).
  Payload indexes: `categories`, `doc_type`.
- The app reuses the collection when its fingerprint matches the KB; `main.py ingest --force` replaces it.
- No API key, bound to 127.0.0.1 (local POC). Data persists in the Docker volume `resolveiq-qdrant_qdrant_storage`.

REST examples:

```bash
curl -s localhost:6333/collections/servewell_kb | python3 -m json.tool
```

```bash
curl -s -X POST localhost:6333/collections/servewell_kb/points/count -H 'Content-Type: application/json' -d '{"exact": true, "filter": {"must": [{"key": "categories", "match": {"value": "Soft Serve"}}]}}'
```

```bash
curl -s -X POST localhost:6333/collections/servewell_kb/points/scroll -H 'Content-Type: application/json' -d '{"limit": 3, "with_payload": ["chunk_id", "categories"], "filter": {"must": [{"key": "doc_type", "match": {"value": "runbook"}}]}}'
```

Embedded mode (`retrieval.qdrant_mode: embedded`) keeps the collection in memory inside the API process instead —
no Docker, but nothing to connect to from outside.

## 6. Logs — where to look

| Question | Where |
|---|---|
| Did the request reach the API? status code, path | the API terminal (uvicorn access log) |
| What did the agent do for one ticket, step by step? | frontend → "What the agent did" / Ticket console; `audit.db` `events`; Langfuse trace (linked from the run) |
| Which LLM, tokens, latency, fallback? | Langfuse generation observations; `audit.db` `events` where `kind='llm'` |
| Which guardrails fired? | frontend Guardrails tab; Langfuse `guardrail` observations at level WARNING; `events` where `kind='guardrail'` |
| What was written to the ITSM / who was notified? | frontend ITSM & audit; `itsm.db` |
| Eval results | frontend Evals; `runtime/eval/reports/<run>/report.md`; Langfuse environment `evaluation`, session `eval-<timestamp>-<split>-openai` |
| Frontend errors | browser dev tools console; the Vite terminal (`http proxy error` = API not running) |

## 7. Reset

Stop the API first, then:

```bash
rm -rf runtime/*
```

```bash
./scripts/langfuse_local.sh reset
```

```bash
docker compose -f infra/qdrant/docker-compose.yml down -v
```

Then ingest again (`uv run main.py ingest`). The source dataset is never modified.
