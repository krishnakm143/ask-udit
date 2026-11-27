"""Command line: chat, ask, fit, graph, serve, eval."""
from __future__ import annotations

import argparse
import os
import sys
import uuid
from pathlib import Path


def _service(delay_ms: int = 0):
    from .config import Settings
    from .service import AgentService

    return AgentService(Settings.from_env(), offline_delay_ms=delay_ms)


def _print_stream(svc, message: str, session_id: str) -> None:
    for ev in svc.stream_turn(message, session_id, channel="api"):
        t = ev["type"]
        if t == "token":
            sys.stdout.write(ev["text"])
            sys.stdout.flush()
        elif t == "replace":
            sys.stdout.write("\n[fact-checked rewrite]\n" + ev["text"])
        elif t == "tool" and ev.get("status") == "start":
            sys.stdout.write(f"\n  · {ev.get('label', ev['name'])}\n")
        elif t == "done":
            src = ", ".join(s["id"] for s in ev["sources"]) or "none"
            trace = " → ".join(f"{n['node']}({n['ms']:.0f}ms)" for n in ev["trace"])
            sys.stdout.write(f"\n\n  sources: {src}\n  trace:   {trace}\n  mode: {ev['mode']} · intent: {ev['intent']} · guard: {ev['guard']}\n\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="askudit", description="Ask Udit: the AI agent that represents Udit Mishra")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("chat", help="interactive chat in the terminal")
    a = sub.add_parser("ask", help="ask one question")
    a.add_argument("question")
    f = sub.add_parser("fit", help="job-description fit analysis from a file")
    f.add_argument("path", type=Path)
    sub.add_parser("graph", help="print the LangGraph diagram (mermaid)")
    s = sub.add_parser("serve", help="run the web server")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    sub.add_parser("eval", help="run the eval suite")
    args = p.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("askudit.api:app", host=args.host, port=args.port, proxy_headers=True, forwarded_allow_ips="*")
        return 0
    if args.cmd == "eval":
        from .evaluate import main as eval_main

        return eval_main([])
    svc = _service(delay_ms=8 if args.cmd == "chat" else 0)
    if args.cmd == "graph":
        print(svc.agent.mermaid())
    elif args.cmd == "ask":
        _print_stream(svc, args.question, uuid.uuid4().hex)
    elif args.cmd == "fit":
        _print_stream(svc, args.path.read_text(encoding="utf-8"), uuid.uuid4().hex)
    elif args.cmd == "chat":
        sid = uuid.uuid4().hex
        print(f"Ask Udit ({svc.mode} mode). Ctrl-D to exit.\n")
        while True:
            try:
                q = input("you › ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if q:
                sys.stdout.write("agent › ")
                _print_stream(svc, q, sid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
