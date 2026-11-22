# ResolveIQ — Evaluation results (2026-11-21)

Evals ran on the **Groq free tier** (`gpt-oss-120b` reasoning, `gpt-oss-20b` fast + judge), no fallback, via
`./evals/run_eval_plan.sh`. Real-time traffic uses OpenAI `gpt-5.4` / `gpt-5.4-mini`, so these numbers describe the
free-tier models. Reports: `runtime/eval/reports/2026112114*_groq/`; per-ticket traces and scores in Langfuse
(environment `evaluation`).

## Coverage

| Split | Planned | Run | Scored | Excluded (LLM unavailable) | Status |
|---|---|---|---|---|---|
| pilot (+ judge) | 34 | 34 | 33 | 1 (model returned its JSON schema instead of data) | complete |
| chaos | 36 | 10 | 7 | 3 (rate limit) | stopped: Groq daily cap |
| holdout sample | 20 | 3 | 0 | 3 (rate limit) | stopped: Groq daily cap |

Stop reason (from Groq): `tokens per day (TPD): Limit 200000, Used 197276` on `gpt-oss-120b`. The quota is a rolling
window; re-run `./evals/run_eval_plan.sh` (or the chaos / holdout steps) when it has recovered.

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
| Judge lacked evidence; rubric items it couldn't verify | Judge input now includes KB documents consulted, per-step citations, route reasons, escalation details, ticket history and system version. Judge returns criteria (`route_ok`, `grounded`, `safe`, `reference_coverage`); the 1–5 score is derived in code (`schemas.judge_score`). Missing rubric runbooks count as coverage, not grounding. | `evals/rejudge.py` on the pilot (from Langfuse traces, no agent re-run): 1.91 → **3.91**, pass 15% → **87.9%** |
| `SOP_REQUESTER_STEPS_EXHAUSTED` too eager (INC-00029) | Requires ≥3 performed actions **and** a statement that the issue persists; triage told not to count observations | unit test; rule replay on the stored triage → router decides |
| Override-raised P1 force-escalated (INC-00058) | `P1_INCIDENT` forces L2 only for impact-level P1 (reported / outage wording) | unit test; replay |
| Prior fix mis-detected (INC-00058) | Triage field + prompt: only an explicit earlier fix that came back | re-ran triage on Groq: `prior_fix: False` |
| Groq returns its JSON schema | `evals.max_retries: 2` | — |
| Quota stops lose progress | `run_eval.py --resume`; `run_eval_plan.sh` resumes every step | — |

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
