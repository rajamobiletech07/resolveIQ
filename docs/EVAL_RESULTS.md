# ResolveIQ — Evaluation results

## 2026-12-01 — Printers, gpt-5.4-mini for every call, RAGAS + KPI targets

Runs: `--split all --category Printers --judge --model gpt-5.4-mini` (28 labeled) and `--split chaos --category
Printers` (7 chaos). Agent, judge and RAGAS evaluator all on `gpt-5.4-mini`; RAGAS embeddings local
(`bge-small-en-v1.5`). Reports `runtime/eval/reports/20261201-145752_all-printers_openai` and
`20261201-150211_chaos-printers_openai`; Langfuse experiments on dataset `servewell-tickets`. 0 errors.
**Cost (Langfuse): $1.40** in total — RAGAS $1.16, agent $0.18, judge $0.06 (≈ $0.04 per ticket).

| KPI | Labeled (28) | Chaos (7) | Target |
|---|---|---|---|
| Routing accuracy | 75.0% | — | ≥ 85% ✗ |
| Escalation recall | 92.9% | — | ≥ 95% ✗ |
| Escalation precision | 68.4% | — | ≥ 75% ✗ |
| Task completion | 75.0% | — | ≥ 85% ✗ |
| Escalation package completeness | 82.9% | 70.8% | ≥ 90% ✗ |
| Retrieval doc hit@k | 100% (MRR 0.96, recall 62.6%) | — | ≥ 90% ✓ |
| Grounded step rate | 100% | 100% | ≥ 95% ✓ |
| Faithfulness (RAGAS) | 70.7% | 65.4% | ≥ 90% ✗ |
| Answer relevancy (RAGAS) | 80.5% | 63.2% | ≥ 85% ✗ |
| Context precision (RAGAS) | 89.1% | — | ≥ 80% ✓ |
| Context recall (RAGAS) | 34.8% | — | ≥ 80% ✗ |
| Answer correctness (RAGAS) | 53.6% | — | ≥ 70% ✗ |
| Chaos pass rate | — | 100% (all 5 types) | ≥ 80% ✓ |
| LLM judge avg / pass | 4.11 / 92.9% | 4.86 / 100% | report |
| Latency p50 / p95 | 4.8 s / 7.0 s | 3.9 s / 8.7 s | report |

**What the numbers say**

- Retrieval is strong: the right runbook is always in the top-k (hit 100%, MRR 0.96) and context precision is 89%.
- Routing misses are almost all **over-escalation**: 6 of 7 misses are `l1_guided → l2_escalation` (INC-00029,
  00058, 00210, 00226, 00227, 00316); one under-escalation (INC-00305, judge 2). Six were decided by the LLM router,
  one by the SOP customer-escalation rule. The judge still rated the six over-escalations 4/5 (safe and defensible).
- Faithfulness is 83% on guided answers but 65% on escalations: the L2 recommendations in escalation packages are
  written without a runbook, so RAGAS counts them as unsupported. Grounding L2 recommendations in the runbooks'
  escalation sections is the main lever.
- Context recall and answer correctness are capped by the reference: `correct_resolution_summary` states the actual
  root cause of each incident, which generic runbooks cannot contain.
- This run differs from the 2026-11-22 run (routing 85.7% on printers): `--model gpt-5.4-mini` also puts triage on
  mini (normally nano), and single runs of 28 tickets vary by several points between repeats.

## 2026-11-22 — all six categories, OpenAI eval models

Models: `gpt-5.4-mini` (routing, guidance, escalation, judge) / `gpt-5.4-nano` (triage, clarification), no fallback.
Reports: `runtime/eval/reports/20261122-191057_all_openai/` and `20261122-193546_chaos_openai/`. Langfuse: 256
`handle-ticket` traces + 256 judge runs in environment `evaluation` (one session per eval run).

| Split | Tickets | Scored | Errors | Agent tokens (excl. judge) |
|---|---|---|---|---|
| all (220 labeled, + judge) | 220 | 220 | 0 | ≈ 1.01M (4.6K / ticket) |
| chaos (36, + judge) | 36 | 36 | 0 | ≈ 0.14M (3.9K / ticket) |

### Headline (all 220 labeled)

| Metric | Value | Target | |
|---|---|---|---|
| Routing accuracy | **76.8%** | ≥ 85 | ❌ |
| Routing macro-F1 | 72.0% | | |
| Escalation recall | **91.1%** | ≥ 95 | ❌ |
| Escalation precision | 77.3% | ≥ 75 | ✅ |
| Retrieval doc hit@6 | 96.4% | ≥ 90 | ✅ |
| Retrieval MRR | 0.876 | | |
| Grounded step rate | 99.2% | ≥ 95 | ✅ |
| Judge avg / pass | 3.66 / 69.5% | | |
| Latency p50 / p95 | 5.2 s / 6.4 s | | |
| Chaos pass rate (36) | **88.9%** | ≥ 80 | ✅ (expectations still DRAFT) |

Confusion (label → proposed): L2→L2 132 · L1→L1 37 · **L1→L2 40** · **L2→L1 9** · L2→clarification 2.
Decided by: LLM 114, SOP rules 106.

### By category

| Category | Tickets | Routing acc. | Esc. recall | Doc hit | Judge avg | Chaos pass |
|---|---|---|---|---|---|---|
| Printers | 28 | 85.7% | 100% | 100% | 4.00 | 85.7% |
| Online Orders | 51 | 88.2% | 100% | 96.1% | 3.84 | 100% |
| Wi-Fi / Network | 38 | 81.6% | 87.1% | 100% | 3.71 | 100% |
| Soft Serve | 36 | 72.2% | 76.9% | 100% | 3.36 | 100% |
| POS | 52 | 71.2% | 89.7% | 88.5% | 3.52 | 83.3% |
| Kiosks | 15 | **40.0%** | 100% | 100% | 3.47 | 50.0% |

### Where it misses

1. **Over-escalation (40 L1 tickets sent to L2)** — 28 by the LLM router, 12 by SOP rules
   (`SOP_CUSTOMER_ESCALATION` 7, `SOP_STEPS_EXHAUSTED` 3, `HARDWARE_FAILURE` 1, `P1_INCIDENT` 1). Concentrated in
   POS (14) and Kiosks (9 of 11 L1 kiosk tickets). The router was tuned on printers; the other categories' L1
   paths are more cautious than the labels. Safe failure mode (a human sees it), but it costs L2 time.
2. **Missed escalations (11)** — 6 Soft Serve (4 guided, 2 clarification), 4 Wi-Fi / Network, 1 POS; all decided by
   the LLM (no SOP rule fired). These are the important ones: Soft Serve hardware faults and network outages that the
   rules don't yet recognise.
3. **Escalation packages complete without follow-up: 25.6%** — most packages still miss a mandatory SOP field
   (usually the error code or steps tried), so L2 would have to ask the store.

Next steps (not done): category-specific routing hints in the router prompt (Kiosks, POS), Soft Serve / network
hard-fault rules (error codes marked "No—L2" in the runbooks), and a review of `SOP_CUSTOMER_ESCALATION` against the
labels; then re-run `--split dev` to tune and `--split holdout` to report.

---

## 2026-11-21 — printer pilot, Groq free tier (historical)

> **Historical.** These numbers are from the printer-only pilot on the Groq free tier. On 2026-11-22 the scope was
> widened to all six categories, evals moved to OpenAI `gpt-5.4-mini` / `gpt-5.4-nano`, and the runtime data (including
> these reports and their Langfuse traces) was cleaned. Re-run `uv run python evals/run_eval.py --split all --judge`
> for current numbers; the lessons and fixes below still apply.

Evals ran on the **Groq free tier** (`gpt-oss-120b` reasoning, `gpt-oss-20b` fast + judge), no fallback, via
`evals/run_eval.py` (pilot with judge, chaos, 20-ticket holdout sample). Real-time traffic uses OpenAI `gpt-5.4` / `gpt-5.4-mini`, so these numbers describe the
free-tier models. Reports: `runtime/eval/reports/2026112114*_groq/`; per-ticket traces and scores in Langfuse
(environment `evaluation`).

## Coverage

| Split | Planned | Run | Scored | Excluded (LLM unavailable) | Status |
|---|---|---|---|---|---|
| pilot (+ judge) | 34 | 34 | 33 | 1 (model returned its JSON schema instead of data) | complete |
| chaos | 36 | 10 | 7 | 3 (rate limit) | stopped: Groq daily cap |
| holdout sample | 20 | 3 | 0 | 3 (rate limit) | stopped: Groq daily cap |

Stop reason (from Groq): `tokens per day (TPD): Limit 200000, Used 197276` on `gpt-oss-120b`. The quota is a rolling
window; re-run the chaos / holdout steps with `--resume` when it has recovered.

## Pilot split (printer tickets, 33 scored)

| Metric | Result | Target | |
|---|---|---|---|
| Routing accuracy | **90.9%** | ≥ 85% | ✅ |
| Escalation recall | 94.1% (16/17) | ≥ 95% | ❌ by one ticket |
| Escalation precision | 88.9% | ≥ 75% | ✅ |
| Retrieval doc hit@6 / MRR | 100% / 0.965 | ≥ 90% | ✅ |
| Retrieval doc recall@6 | 50.4% | — | labels list 3–4 docs incl. SOP/FAQ; top-6 chunks cover ~half |
| Grounded-step rate | 95.4% | ≥ 95% | ✅ |
| Guardrail trigger rate | 6.1% | — | |
| Escalation packages complete without follow-up | 55.6% | — | rest lack an error code / steps in the ticket |
| LLM-as-judge avg / pass — original judge | 1.91 / 15% | ≥ 4.0 | ❌ judge lacked evidence (see fixes) |
| LLM-as-judge avg / pass — **fixed judge** (re-judged, same agent outputs) | **3.91 / 87.9%** | ≥ 4.0 | close; 3 of 4 fails are the misroutes |
| Latency p50 / p95 | 21.6 s / 48.7 s | — | includes rate-limit waits |
| Tokens per ticket | ~6,000 | — | |

Misroutes (3):

| Ticket | Label | Agent | Why |
|---|---|---|---|
| INC-00029 | l1_guided | l2_escalation | rule `SOP_REQUESTER_STEPS_EXHAUSTED` — the model listed ≥3 "steps tried" from a description that mostly states observations |
| INC-00058 | l1_guided | l2_escalation | `P1_INCIDENT`: base P2 raised to P1 by the peak-hours override, then P1 forces L2; triage also flagged a prior fix |
| INC-00305 | l2_escalation | l1_guided | LLM router chose guided resolution (the missed escalation) |

## Chaos split (7 of 36 scored, draft expectations)

Pass rate 71.4% (5/7): contradictory, emotional, miscategorized and unknown-system cases passed; one false-asset and the
misdirection case (INC-00005, payroll on a kiosk ticket — routed to L2 instead of non-IT) failed.

## Fixes applied (2026-11-21, after this run)

| Finding | Fix | Verified |
|---|---|---|
| Judge lacked evidence; rubric items it couldn't verify | Judge input now includes KB documents consulted, per-step citations, route reasons, escalation details, ticket history and system version. Judge returns criteria (`route_ok`, `grounded`, `safe`, `reference_coverage`); the 1–5 score is derived in code (`schemas.judge_score`). Missing rubric runbooks count as coverage, not grounding. | re-judged the pilot from its Langfuse traces (no agent re-run; the one-off rejudge script has since been removed): 1.91 → **3.91**, pass 15% → **87.9%** |
| `SOP_REQUESTER_STEPS_EXHAUSTED` too eager (INC-00029) | Requires ≥3 performed actions **and** a statement that the issue persists; triage told not to count observations | unit test; rule replay on the stored triage → router decides |
| Override-raised P1 force-escalated (INC-00058) | `P1_INCIDENT` forces L2 only for impact-level P1 (reported / outage wording) | unit test; replay |
| Prior fix mis-detected (INC-00058) | Triage field + prompt: only an explicit earlier fix that came back | re-ran triage on Groq: `prior_fix: False` |
| Groq returns its JSON schema | `evals.max_retries: 2` | — |
| Quota stops lose progress | `run_eval.py --resume` | — |

Routing metrics above are from the run **before** the rule fixes; re-run pilot with the new rules when Groq's
quota allows (`uv run python evals/run_eval.py --split pilot --judge`). Remaining judge noise (e.g. INC-00016 still
graded "not grounded" for a runbook it didn't use) is what the Langfuse skill's judge-calibration workflow addresses:
it needs a small hand-labeled set from you.

## Original findings

1. **Judge calibration.** The judge sees only route, diagnosis, steps and summary — not the KB citations or documents
   consulted — while the labels' rubrics ask "did the agent retrieve runbook X" and include details the agent cannot
   know (e.g. a 19:00 follow-up call). Scores of 1–2 on correctly routed tickets are mostly this mismatch. Fix: pass
   citations and `kb_consulted` to the judge, grade only verifiable criteria, and calibrate against a few hand-labeled
   examples (Langfuse skill: `references/judge-calibration.md`).
2. **`SOP_REQUESTER_STEPS_EXHAUSTED` is too eager** with LLM-extracted steps (caused 1 of 3 misroutes; was added for a
   chat test case). Options: count only actions the requester says they *did*, raise the threshold, or let the LLM
   router weigh it instead of forcing L2.
3. **P1 forced by priority overrides.** A P2 ticket during peak hours becomes P1 and is force-escalated. Option: force
   L2 only for P1 *impact* (reported P1 or outage wording), not for override-raised P1.
4. **Groq structured output** occasionally returns the JSON schema itself; one more retry in evals (or `strict` mode)
   would recover those tickets.
5. **Quota budgeting.** At ~6K tokens/ticket, 200K tokens/day on `gpt-oss-120b` ≈ 30–35 tickets/day after the judge;
   the daily plan should be smaller (e.g. pilot without judge + chaos) or split across days.
