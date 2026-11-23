"""ResolveIQ command line.

    uv run main.py status                      # provider + KB status
    uv run main.py ingest [--force]            # build DuckDB + embed the KB into Qdrant (first run downloads models)
    uv run main.py run INC-00068               # run one dataset ticket (or a path to a ticket JSON)
    uv run main.py chat "Receipt printer at counter 2 is offline"
    uv run main.py eval --split all [--category "Soft Serve"] [--judge]
    uv run main.py api [--port 8000]           # REST API for the React frontend (docs at /docs)

Add --provider mock|openai|groq to any command to override the configured provider.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _settings(provider: str | None):
    from resolveiq.config import load_settings

    return load_settings(overrides={"llm.provider": provider} if provider else None)


def main() -> int:
    p = argparse.ArgumentParser(prog="resolveiq", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["status", "ingest", "run", "chat", "eval", "api"])
    p.add_argument("target", nargs="?", help="ticket id / JSON path / chat message")
    p.add_argument("--provider", choices=["openai", "groq", "mock"])
    p.add_argument("--force", action="store_true")
    p.add_argument("--approve", choices=["ask", "yes", "no"], default="yes",
                   help="HITL in the CLI: yes=auto-approve, no=auto-reject, ask=prompt")
    p.add_argument("--split", default="dev")
    p.add_argument("--limit", type=int)
    p.add_argument("--judge", action="store_true")
    p.add_argument("--category", help="eval only: one category, e.g. \"Soft Serve\"")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()

    if a.command == "api":
        import uvicorn

        uvicorn.run("resolveiq.api.app:app", host=a.host, port=a.port)
        return 0

    if a.command == "eval":
        args = [sys.executable, str(ROOT / "evals" / "run_eval.py"), "--split", a.split]
        if a.limit:
            args += ["--limit", str(a.limit)]
        if a.judge:
            args.append("--judge")
        if a.category:
            args += ["--category", a.category]
        if a.provider:
            args += ["--provider", a.provider]
        return subprocess.call(args)

    settings = _settings(a.provider)
    if a.command == "status":
        from resolveiq.services import build_services

        svc = build_services(settings)
        print(json.dumps({"providers": svc.llm.status(), "kb": svc.kb.stats(),
                          "dataset": str(settings.dataset_dir), "tickets_loaded": len(svc.data.tickets)}, indent=2))
        return 0
    if a.command == "ingest":
        from resolveiq.services import build_services

        svc = build_services(settings)
        print(json.dumps({"duckdb": svc.data.build(), "knowledge_base": svc.kb.ingest(force=a.force)}, indent=2,
                         default=str))
        return 0

    from resolveiq.cli_format import render
    from resolveiq.engine import ResolveIQ

    engine = ResolveIQ(settings)
    mode = "interactive" if a.approve == "ask" else ("auto_approve" if a.approve == "yes" else "auto_reject")
    if a.command == "run":
        target = a.target or "INC-00068"
        path = Path(target)
        raw = json.loads(path.read_text()) if path.exists() else engine.svc.data.get_ticket(target)
        if raw is None:
            print(f"Ticket {target} not found", file=sys.stderr)
            return 1
        out = engine.run(raw, source="cli", hitl_mode=mode)
    else:
        out = engine.run_text(a.target or "", source="cli", hitl_mode=mode)
    while out.status == "awaiting_approval":
        print(render(out))
        ans = input("Approve? [y/N] ").strip().lower()
        out = engine.resume(out.thread_id, approved=ans == "y", reviewer="CLI user")
    print(render(out))
    return 0


if __name__ == "__main__":
    from resolveiq.observability import tracing

    try:
        raise SystemExit(main())
    finally:
        tracing.shutdown()  # flush queued Langfuse spans before the process exits
