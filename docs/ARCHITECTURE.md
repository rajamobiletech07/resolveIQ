# ResolveIQ — Architecture

ServeWell ResolveIQ is an agentic L1 IT-support copilot built for the phData Applied AI Solutions Architect
challenge. It runs **on a locally simulated phData Intelligence Platform**: the platform's building blocks
(structured data, retrieval, ITSM tools, governance, observability) are real local components behind the same
interfaces a production deployment would use.

> Audience guide: §1–2 are for everyone (what it does and why it is safe). §3–8 are for technical reviewers.

---

## 1. The problem in one picture

```mermaid
flowchart LR
  subgraph Today
    SM1[Store manager] -->|call / ticket, 30-45 min wait| L1[L1 agent]
    L1 -->|swivel-chair| KB1[(Confluence / SharePoint / PDFs)]
    L1 --> ITSM1[(ITSM)]
    L1 --> CMDB1[(CMDB)]
    L1 -->|incomplete handoff| L2[L2 engineer]
  end
  subgraph With ResolveIQ
    SM2[Store manager] --> AG[ResolveIQ agent suite]
    AG -->|hybrid RAG| KB2[(Indexed KB)]
    AG -->|typed tools| DATA[(Tickets · Assets · SLA · Version matrix)]
    AG -->|grounded steps in seconds| SM2
    AG -->|SOP-complete package| HITL{Human approval / L2}
  end
```

**What changes for the business:** the store gets a grounded answer in seconds instead of 30–45 minutes; repetitive
runbook tickets are guided without an L1 agent; L2 receives only tickets that need L2, with every SOP-mandatory field
already filled in; every decision is explainable and audited.

## 2. Design principle

> **Agentic where it adds value, deterministic where it must be safe.**

- The LLM only does what needs language understanding: reading the ticket, choosing between documented options,
  writing guidance and summaries.
- Facts (asset, SLA, known bugs, history) come from **tools**; policy (priority overrides, escalation triggers,
  mandatory fields, allowed actions) is **code**; both are unit-tested and cited by name in the audit trail.
- Every LLM output is schema-validated and passes output guardrails before anyone sees it.
- Anything that changes the store's equipment needs a **human click**.

## 3. Component view

```mermaid
flowchart TB
  UI[React frontend<br/>Chat · Ticket console · Approvals · ITSM & audit · Memory · Evals]
  API[REST API - FastAPI]
  CLI[CLI / eval harness]
  subgraph Engine[ResolveIQ engine - LangGraph]
    G[StateGraph of 12 nodes<br/>SQLite checkpointer for pause/resume]
  end
  subgraph Platform[Simulated phData Intelligence Platform]
    DS[Data service<br/>DuckDB file built from CSV/JSON]
    KB[KB index<br/>Qdrant server hybrid dense+BM25, fastembed]
    IT[ITSM + notifications + automations<br/>SQLite]
    GW[LLM gateway<br/>OpenAI → Groq → safe default]
    AU[Audit log<br/>SQLite, PII-masked]
    LF[Langfuse traces<br/>self-hosted, PII-masked]
  end
  RULES[SOP rules engine]
  GR[Guardrails<br/>input · grounding · policy · confidence]
  UI --> API --> Engine
  CLI --> Engine
  Engine --> DS & KB & IT & GW & RULES & GR
  Engine --> AU
  GW -.-> LF
```

| Platform building block (brief) | POC implementation | Production equivalent |
|---|---|---|
| Structured IT data (tickets, assets, SLA, telemetry) | `platform_sim/data_service.py` — DuckDB over the dataset | Snowflake tables / semantic model |
| Retrieval (RAG) over runbooks | `platform_sim/kb_index.py` — Qdrant + fastembed | Platform vector service / Cortex Search |
| Tooling endpoints (update incident, comment, automation) | `platform_sim/itsm_mock.py` — SQLite | ServiceNow / JSM APIs, automation runner |
| Governance & observability | `observability/audit.py` + Langfuse tracing (`observability/tracing.py`) | Platform audit + tracing |
| Model access | `llm/provider.py` — OpenAI primary, Groq fallback | Azure OpenAI / private endpoint in client tenant |

## 4. Agent graph (generated from the code)

```mermaid
graph TD;
  __start__([start]) --> input_guard;
  input_guard -.-> triage;
  input_guard -.->|empty/invalid ticket| act;
  triage --> enrich --> retrieve --> router;
  router -.->|l1_guided / l1_self_service| resolve;
  router -.->|l2_escalation| escalate;
  router -.->|needs_clarification| clarify;
  router -.->|non_it| redirect;
  resolve --> output_guard;
  output_guard -.->|passes| hitl_gate;
  output_guard -.->|not enough grounded steps| escalate;
  escalate --> hitl_gate;
  hitl_gate -.->|reviewer rejected L1 answer| escalate;
  hitl_gate -.-> act;
  clarify --> act;
  redirect --> act;
  act --> __end__([end]);
```

| # | Node | Kind | Model tier | Responsibility |
|---|---|---|---|---|
| 0 | Input Guard | deterministic | — | schema validation, withhold `resolution_notes`/`status` (label leakage), prompt-injection scan, PII masking for logs |
| 1 | Triage Agent | LLM | fast | category (re-classify if wrong), symptoms, exact error codes, steps tried, IT vs non-IT, vague, sentiment, escalation request, prior-fix mention |
| 2 | Enrichment | tools | — | store, asset (CMDB), asset/category consistency, version-matrix known bug, warranty, recurring count, SOP priority overrides, SLA deadlines, similar resolved tickets, related tickets |
| 3 | Retrieval | tools | — | hybrid dense + BM25 query in Qdrant, filtered by category (+ General SOPs) |
| 4 | Decision Router | rules → LLM | reasoning | SOP hard rules first; LLM decides the rest; LLM failure → safe default L2 |
| 5a | Resolution Agent | LLM | reasoning | step-by-step guidance, each step cites a `chunk_id`; may propose one pre-approved automation |
| 5b | Escalation Agent | LLM + template | reasoning | SOP L1→L2 package: summary, asset, error codes, steps tried, impact, priority + justification, SLA, contacts, notify list, missing fields |
| 5c | Clarification | LLM | fast | 2–4 targeted questions |
| 5d | Redirect | deterministic | — | non-IT → HR/payroll, billing → Billing@servewell.in |
| 6 | Output Guard | deterministic | — | grounding, forbidden actions, automation allow-list, min grounded steps, confidence gate |
| 7 | HITL Gate | LangGraph `interrupt()` | — | pause for human approval; resume from checkpoint |
| 8 | Action & Comms | tools | — | ITSM status/queue, work note, requester reply, L2/on-call/manager notifications, approved automation run |

### Why a supervised workflow, not a free-form multi-agent chat

| Option | Verdict | Reason |
|---|---|---|
| Single ReAct agent with all tools | ✗ | tool order and SOP compliance not guaranteed; hard to evaluate per step; behaviour shifts when the fallback model answers |
| Autonomous multi-agent conversation | ✗ | non-deterministic, token-hungry (burns the free fallback quota), hard to audit |
| **Specialist nodes in an explicit LangGraph** | ✅ | deterministic skeleton, LLM only where judgment is needed, each node testable, HITL and checkpoints built in, new categories = config + runbooks |

## 5. Retrieval (RAG) design

- **Corpus:** 32 runbooks, 6 FAQs, 3 SOPs, 7 system specs → 48 documents, **676 chunks**.
- **Chunking:** markdown split by H2 section, long sections split again at H3. Each chunk is a self-contained block
  (e.g. "Immediate Steps") with a stable citable id: `runbooks/printer-offline.md#immediate-steps-first-2-minutes`.
- **Metadata:** `doc_type` (runbook/faq/sop/spec), `categories` (from file name; `pos-printer-integration` → POS +
  Printers; SOPs → General), `systems` mentioned.
- **Hybrid search:** dense `BAAI/bge-small-en-v1.5` (paraphrases) + sparse `Qdrant/bm25` (exact tokens such as `E04`,
  `TM-T88VI`, `v4.2.1`), fused with Reciprocal Rank Fusion, filtered by triage category + General.
- **Version matrix is not embedded** — it is a table queried exactly by the enrichment tool.
- **Grounding contract:** the Resolution Agent may only use the excerpts it is given and must cite a `chunk_id` per
  step; the Output Guard verifies the citation exists and that the step's content words appear in the cited chunk.

## 6. Decision logic (SOP rules → LLM → safe default)

Hard rules (`rules/sop_rules.py`, from `kb/sop/escalation-procedure.md`), first forcing rule wins:

| Rule id | Route | Trigger |
|---|---|---|
| NON_IT_REQUEST | non_it | triage says not an IT incident |
| SOP_BILLING | non_it | invoice/billing/licence wording (SOP do-not-escalate #3) |
| VAGUE_TICKET | needs_clarification | device/symptom unclear |
| UNKNOWN_SYSTEM | l2_escalation | `system_version` not in version matrix / KB — no guessing |
| SOP_CUSTOMER_ESCALATION | l2_escalation | requester asks for escalation/manager |
| SOP_STEPS_EXHAUSTED | l2_escalation | ≥ 2 ticket-history entries (L1 already worked it) — in the data 84 of 87 such tickets are L2 |
| REPEAT_ISSUE_AFTER_GUIDED_FIX | l2_escalation | same asset and symptom (or the store says the fix did not hold) within 7 days of a guided fix (long-term memory, chat) |
| SOP_REQUESTER_STEPS_EXHAUSTED | l2_escalation | requester already tried ≥ 3 distinct troubleshooting steps (SOP Step 2) |
| RECURRING_AFTER_FIX | l2_escalation | requester says a prior fix did not hold |
| HARDWARE_FAILURE | l2_escalation | burning smell, won't power on, physical damage… |
| P1_INCIDENT | l2_escalation | final priority P1 (+ on-call) |
| SOP_DO_NOT_ESCALATE | l1_self_service | how-to / password / reports (SOP do-not-escalate #1) |

If no rule forces a route, the LLM router chooses using the evidence (triage, asset, known bug, history, similar
tickets, KB match strength). If every provider fails, the route is **L2 escalation** (safe default).

**Priority:** base priority (ticket or impact wording) + SOP overrides (peak 11–14/18–21 +1, recurring > 2 in 30 days
+1, corporate/VIP +1, known workaround −1), net change capped at ±`priority.max_shift` (default 1) to avoid inflation;
customer escalation forces at least P2.

**Confidence:** 0.3·triage + 0.4·router + 0.3·retrieval-match − penalties (injection 0.20, asset/category mismatch
0.10, asset not in CMDB 0.05, category corrected 0.05, steps dropped by guardrail 0.10). Below 0.60 an L1 answer needs
human review.

## 7. Autonomy line and human-in-the-loop

| Action | Mode |
|---|---|
| Read data, search KB, classify, compute priority/SLA | autonomous |
| Send grounded L1 guidance (category in scope, confidence ≥ threshold, no flags) | autonomous |
| Write ticket status, work note, routing, L2 notification | autonomous, audited |
| Run a pre-approved automation (spooler restart, test print, POS app restart…) | **human approval** |
| P1 → page on-call | **human confirmation** |
| Low confidence, guided fix for a category not yet in scope, injection-flagged L1 answer | **human review** (reject → L2) |
| Self-service how-to answer (KB article) | autonomous; never carries an automation |
| Firmware, factory reset, registry/BIOS, opening devices, refunds | **forbidden** (removed by policy guardrail) |

The HITL gate uses LangGraph `interrupt()`; the run is checkpointed in SQLite and resumed from the Approvals page,
the Chat page, or the CLI — even after an app restart.

## 8. LLM strategy and fallback

| Role | Provider / model | Notes |
|---|---|---|
| Primary | OpenAI — `reasoning` tier for router/resolution/escalation, `fast` tier for triage/clarify/judge | exact model names are set by you in `config/settings.yaml` |
| Fallback | Groq free tier — `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | free, fast; limited daily quota → used only for fallback |
| Evals | OpenAI `gpt-5.4-mini` (reasoning + judge) / `gpt-5.4-nano` (fast) | cheap, same family as real time, no fallback |
| Offline | `mock` — deterministic heuristics | for tests and key-less demos; not a quality benchmark |

Per call: primary → schema retry (`max_retries`) → on API error/timeout/429/not configured → fallback → all failed →
`LLMUnavailable` → node safe default (heuristic triage, L2 route, template escalation/clarification). The audit log
records which provider answered every call.

## 8b. Memory

- Short-term: LangGraph `SqliteSaver` checkpoints each run (pause for approval, resume after restart).
- Long-term (chat): per-store **episodic** (past tickets) and **semantic** (store facts) memory in LangGraph
  `SqliteStore` with semantic search and 90-day TTL; recalled after triage, written after the reply. See
  `docs/MEMORY.md`.

## 9. Observability & audit

- `runtime/audit.db` — `runs` (route, confidence, latency, tokens, cost, providers, fallback, guardrail failures) and
  `events` (every node, LLM call, guardrail, HITL decision) with PII-masked payloads.
- `runtime/itsm.db` — what the agent wrote: tickets, internal/public comments, notifications, automation runs,
  approvals.
- Langfuse traces (self-hosted v4): one trace per ticket run, every node a typed observation (agent / retriever /
  tool / guardrail), LLM calls as generations with tokens and reasoning, sessions per chat, human approvals and eval
  results as scores, PII masked at export. See `docs/OBSERVABILITY.md`.

## 10. Scale-up path ("think big")

1. **More incident types:** all six dataset categories are in scope today. A new type = runbooks + the category in
   `pilot.deep_categories` (leave it out at first to keep guided fixes under human review) + automations in
   `config/automations.yaml`. No code change.
2. **More brands/regions:** dataset paths and SOP thresholds are configuration; the data service is a thin SQL layer
   that maps to Snowflake views.
3. **Production platform:** swap the `platform_sim` adapters for real ServiceNow/Snowflake/vector endpoints behind the
   same method signatures; point the LLM gateway at the client's Azure OpenAI.
4. **Operating model:** shadow mode → assist mode (HITL on everything) → partial autonomy for categories whose eval
   metrics stay above target, monitored weekly with the eval harness on newly closed tickets.
