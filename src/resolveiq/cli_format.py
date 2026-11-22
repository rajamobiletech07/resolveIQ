"""Plain-text rendering of a run for the CLI scripts."""
from __future__ import annotations

from resolveiq.engine import RunOutcome


def render(out: RunOutcome) -> str:
    s = out.state
    lines = [f"=== {s.get('ticket', {}).get('ticket_id')} · thread {out.thread_id} · {out.status.upper()}"]
    for t in s.get("trace", []):
        lines.append(f"  [{t['node']}] {t['summary']}")
    if out.status == "awaiting_approval":
        lines.append(f"  >>> waiting for human approval: {out.interrupt.get('reasons')}")
        return "\n".join(lines)
    lines.append(f"  route={s.get('route')} (proposed {s.get('proposed_route')}) · confidence={s.get('confidence', 0):.2f}"
                 f" · status={s.get('status')}")
    failed = [g['name'] for g in s.get('guardrails', []) if not g.get('passed')]
    lines.append(f"  guardrails failed: {failed or 'none'}")
    lines.append("  --- requester message ---")
    lines += ["  " + l for l in (s.get("requester_message") or "").splitlines()]
    return "\n".join(lines)
