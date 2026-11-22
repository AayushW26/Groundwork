"""`groundwork` command line.

    groundwork demo                    build the demo world (git repo, docs, PDF, telemetry), index it, pin the tool manifest
    groundwork ingest                  incremental re-index of the world's repo (re-embeds only changed hashes)
    groundwork ask "..." --user sam    ask one question
    groundwork serve --port 8000       API + web console
    groundwork mcp [--http :8765]      MCP tool server (stdio by default)
    groundwork mcp-lock                re-pin the tool manifest after a REVIEWED change
    groundwork eval --gate             golden set, naive baseline, ablations, CI gates
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:  # pragma: no cover
            pass


def _world(args):
    from groundwork.config import World

    return World.load(args.world)


def cmd_demo(args) -> int:
    from demo.build_corpus import build
    from groundwork import clock
    from groundwork.config import World
    from groundwork.index.embeddings import get_embedder
    from groundwork.index.store import Store
    from groundwork.ingest.pipeline import ingest
    from groundwork.tools.gateway import pin_tools

    out = Path(args.world or World.load().root)
    res = build(out, clock.parse_iso(args.now) if args.now else None)
    world = World.load(out)
    if world.index_db.exists():
        for ext in ("", "-wal", "-shm"):
            Path(str(world.index_db) + ext).unlink(missing_ok=True)
    store = Store(world.index_db)
    rep = ingest(world.repo, store, get_embedder(), progress=lambda m: print("  " + m))
    print(f"indexed: {rep.chunks} chunks, {rep.nodes} nodes, {rep.edges} edges, {rep.findings} findings in {rep.seconds}s (embedder {rep.embed_model})")
    store.close()
    pinned = pin_tools(world)
    print(f"pinned {len(pinned['tools'])} MCP tools ({pinned['protocol']}) -> {pinned['lockfile']}")
    print(f"regression SHA: {res['regression_sha']}")
    print("next: groundwork serve   (open http://127.0.0.1:8000) or groundwork ask \"...\" --user sam")
    return 0


def cmd_ingest(args) -> int:
    from groundwork.index.embeddings import get_embedder
    from groundwork.index.store import Store
    from groundwork.ingest.pipeline import ingest

    world = _world(args)
    store = Store(world.index_db)
    rep = ingest(args.repo or world.repo, store, get_embedder(), last_n_commits=args.last_n, progress=lambda m: print("  " + m))
    print(json.dumps(rep.as_dict(), indent=2))
    return 0


def cmd_ask(args) -> int:
    from groundwork.agent.engine import GroundworkAgent
    from groundwork.agent.runtime import build_runtime

    rt = build_runtime(_world(args))
    try:
        r = GroundworkAgent(rt).ask(args.question, args.user, use_cache=not args.no_cache)
    finally:
        rt.close()
    if args.json:
        print(json.dumps(r, indent=2, default=str))
        return 0
    print(r["answer"])
    sec = r["security"]
    print(f"\n— {r['user']} · intents {r['intents']} · faithfulness {r['faithfulness']} ({r['claims_total']} claims, {r['claims_struck']} struck)"
          f" · {r['latency_ms']:.0f} ms · fingerprint {sec['fingerprint']} · withheld={sec['withheld']} · post-filter violations={sec['post_filter_violations']}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from groundwork.api.app import create_app

    app = create_app(_world(args))
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def cmd_mcp(args) -> int:
    from groundwork.tools.mcp_server import main as mcp_main

    argv = ["--world", str(_world(args).root)]
    if args.http:
        argv += ["--http", args.http]
    mcp_main(argv)
    return 0


def cmd_mcp_lock(args) -> int:
    from groundwork.tools.gateway import pin_tools

    r = pin_tools(_world(args), args.transport)
    print(f"pinned {len(r['tools'])} tools (protocol {r['protocol']}) -> {r['lockfile']}")
    for name, h in sorted(r["tools"].items()):
        print(f"  {name:18s} {h[:16]}")
    return 0


def cmd_eval(args) -> int:
    from groundwork.eval.runner import run_eval

    return run_eval(_world(args), gate=args.gate, report_dir=args.report_dir, quick=args.quick, llm=args.llm)


def main(argv: list[str] | None = None) -> int:
    _utf8()
    ap = argparse.ArgumentParser(prog="groundwork", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", default=None, help="world directory (default ./demo_world or $GROUNDWORK_WORLD)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("demo", help="build and index the demo world")
    p.add_argument("--now", default=None, help="ISO timestamp to treat as now")
    p.set_defaults(fn=cmd_demo)
    p = sub.add_parser("ingest", help="incremental re-index")
    p.add_argument("--repo", default=None)
    p.add_argument("--last-n", type=int, default=30)
    p.set_defaults(fn=cmd_ingest)
    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("--user", default="alice")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("serve", help="API + console")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("mcp", help="MCP tool server")
    p.add_argument("--http", default=None, help="host:port for streamable HTTP (default: stdio)")
    p.set_defaults(fn=cmd_mcp)
    p = sub.add_parser("mcp-lock", help="re-pin the tool manifest")
    p.add_argument("--transport", default=None)
    p.set_defaults(fn=cmd_mcp_lock)
    p = sub.add_parser("eval", help="evaluation and CI gates")
    p.add_argument("--gate", action="store_true", help="exit non-zero if a gate fails")
    p.add_argument("--report-dir", default="eval")
    p.add_argument("--quick", action="store_true", help="skip ablations and the baseline latency loop")
    p.add_argument("--llm", action="store_true", help="also run the optional Ragas adapter when a key is present")
    p.set_defaults(fn=cmd_eval)
    args = ap.parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
