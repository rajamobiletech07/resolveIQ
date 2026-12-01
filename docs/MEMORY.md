# ResolveIQ — Long-term memory (per store)

Chat runs remember each store across conversations. Built on LangGraph's **`SqliteStore`** (persistent, semantic
search with `sqlite-vec`, TTL) using the same local embedding model as the knowledge base — no extra API calls for
storage or search. Short-term memory (pause/resume of one run) remains the LangGraph `SqliteSaver` checkpointer.

| Memory | Namespace | What is stored | Written when |
|---|---|---|---|
| **Episodic** | `("stores", <store_id>, "episodes")` | one record per completed chat run: ticket id, date, category, summary, asset, route, priority, guidance steps given, automation run, human decision | every completed chat run with route L1 guided / self-service / L2 |
| **Semantic** | `("stores", <store_id>, "facts")` | durable store facts, e.g. "Counter 2 uses receipt printer PRN-0019-P2, an EpsonTM-T88VI" (kind: asset, location, environment, recurring_issue, preference) | after the same runs: one fast-tier LLM call (`extract-store-facts`) proposes 0–3 facts |

Scope: **per store** (`store_id` from the chat's Store ID field, or an asset / store id in the message). No personal
data in keys. If the store is unknown, memory is skipped for that run.

## How the agent uses it

```
input_guard → triage → recall_memory → enrich → retrieve → router → … → act → update_memory
```

1. **recall_memory** (`retriever`): semantic search of the store's facts and past tickets for this issue.
2. **Asset from memory:** if the message has no asset id, enrichment takes it from a remembered fact whose asset
   belongs to this store and matches the category (flag `asset_from_memory`).
3. **Repeat-issue rule** `REPEAT_ISSUE_AFTER_GUIDED_FIX`: a guided fix for the same category (and asset, when both
   known) at the same store within `memory.repeat_issue_window_days` (7), **and** evidence that the same problem came
   back: the same symptom (the subcategories share their symptom words, e.g. "Printer Offline" / "Receipt Printer
   Offline"; generic ones like "Printers" never count) or the store says an earlier fix did not hold
   (`triage.mentions_prior_fix`) → L2 escalation. A different symptom on the same printer (offline, then a paper jam)
   is a new issue and is guided normally. The steps given last time are added to the escalation package's
   "steps tried". (Tightened 2026-12-01: matching on category + asset alone escalated fresh T01/T02 reports.)
4. **Prompts:** router evidence and the resolution / escalation prompts get a `<store_memory>` block — declared as
   data, never instructions; resolution must not repeat steps already given for the same issue.
5. **update_memory** (`chain` → `extract-store-facts` generation): saves the episode and new facts.

## Safety and quality

- **PII:** values are masked (phones, e-mails, cards, `submitted_by` etc.) before saving; the fact prompt forbids
  personal data.
- **Prompt injection:** facts matching the injection scanner are dropped; memory is passed to the LLM as data.
- **Quality:** facts below `min_fact_confidence` (0.7) are dropped; symptoms / the current problem are not facts
  (they live in episodes); semantic duplicates (cosine ≥ 0.9 with an existing fact, same embedding model) are skipped.
- **Retention:** entries expire after `memory.ttl_days` (90) via the store's TTL sweeper.
- **Isolation:** only sources in `memory.sources` (default `chat`) read or write memory — evals, batch, CLI and
  Ticket console never do, so evaluation results are not contaminated.
- **Control:** the **🧠 Memory** page lists facts and episodes per store; delete single entries or forget a store.

## Configuration (`config/settings.yaml` → `memory:`)

| Key | Default | Meaning |
|---|---|---|
| `enabled` | true | master switch |
| `sources` | [chat] | run sources that use memory |
| `db` | runtime/memory.db | SQLite file (git-ignored) |
| `ttl_days` | 90 | expiry |
| `repeat_issue_window_days` | 7 | repeat-issue rule window |
| `max_episodes` / `max_facts` | 3 / 5 | recalled per run |
| `min_fact_confidence` | 0.7 | fact acceptance threshold |

## Verified (2026-11-22, OpenAI gpt-5.4 / gpt-5.4-mini)

Turn 1 (store SW-0019): "counter 2 receipt printer PRN-0019-P2 shows Offline" → L1 guided; saved episode + fact
"Counter 2 uses receipt printer PRN-0019-P2, an EpsonTM-T88VI." Turn 2: "Counter 2 receipt printer is offline again…"
(no asset id) → asset recalled from memory, `REPEAT_ISSUE_AFTER_GUIDED_FIX` → L2 with the 5 earlier steps listed as
tried. Langfuse traces show `recall-store-memory`, `update-store-memory` and `extract-store-facts`; no PII.
Tests: `tests/test_memory.py` (masking, de-duplication, injection filter, repeat detection, end-to-end chat, evals
isolated).

Re-verified 2026-12-01 (OpenAI, throwaway databases): T01 → L1 guided, T02 → L1 guided, T16 → L2
(`RECURRING_AFTER_FIX` + `REPEAT_ISSUE_AFTER_GUIDED_FIX`, evidence "same symptom"), then "PRN-0019-P2 has a paper
jam" → L1 guided (new symptom, not a repeat).

**Demo tip:** memory lasts 90 days and the repeat window is 7 days, so re-sending the same test message for the same
store within a week escalates by design. Clear it on **Store memory → Forget everything about SW-0019** (or
`DELETE /api/memory/SW-0019`) before a demo.

## Limits / next steps

- No user-level memory (by design: no login; per store only).
- Facts are not re-validated against the CMDB after saving; a moved device keeps its old fact until it expires or is
  deleted on the Memory page.
- Episodes record the agent's guidance, not whether it worked; a "fixed / not fixed" confirmation from the requester
  would let memory learn which steps work per store.
