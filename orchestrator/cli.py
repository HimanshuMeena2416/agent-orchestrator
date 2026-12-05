"""Command line interface.

    agent-orchestrator run                     # the example workflow, offline
    agent-orchestrator graph                   # print it as Mermaid
    agent-orchestrator trace <run.jsonl>       # render a saved trace as a tree
    agent-orchestrator checkpoints <dir>       # list paused runs
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path


def cmd_graph(args) -> int:
    from examples.research_workflow import build_graph

    graph = build_graph()
    if args.json:
        print(json.dumps(graph.describe(), indent=2))
    else:
        print(graph.to_mermaid())
    return 0


def cmd_run(args) -> int:
    from examples.research_workflow import main

    asyncio.run(main())
    return 0


def cmd_trace(args) -> int:
    """Render a saved JSONL trace as a span tree."""
    path = Path(args.path)
    if not path.exists():
        print(f"no such trace file: {path}", file=sys.stderr)
        return 1

    spans = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not spans:
        print("trace file is empty", file=sys.stderr)
        return 1

    children: dict[str | None, list[dict]] = {}
    for span in spans:
        children.setdefault(span.get("parent_id"), []).append(span)

    def walk(span: dict, prefix: str, last: bool) -> None:
        connector = "└─ " if last else "├─ "
        mark = {"ok": "", "error": " ✗"}.get(span.get("status", ""), "")
        usage = span.get("usage") or {}
        detail = f"{span.get('duration_ms', 0):.1f}ms"
        if usage.get("total_tokens"):
            detail += f"  {usage['total_tokens']}tok  ${usage.get('cost_usd', 0):.6f}"
        print(f"{prefix}{connector}{span['name']} [{span['kind']}]{mark}  ·  {detail}")
        if span.get("error"):
            print(f"{prefix}{'   ' if last else '│  '}   ! {span['error']}")
        kids = children.get(span["span_id"], [])
        for index, kid in enumerate(kids):
            walk(kid, prefix + ("   " if last else "│  "), index == len(kids) - 1)

    roots = children.get(None, [])
    for index, root in enumerate(roots):
        walk(root, "", index == len(roots) - 1)

    errors = sum(1 for s in spans if s.get("status") == "error")
    print(f"\n{len(spans)} spans, {errors} error(s)")
    return 0


def cmd_checkpoints(args) -> int:
    from orchestrator.checkpoint import FileCheckpointStore

    store = FileCheckpointStore(args.directory)
    tokens = store.list_tokens()
    if not tokens:
        print(f"no checkpoints in {args.directory}")
        return 0
    for token in tokens:
        checkpoint = store.load(token)
        reason = checkpoint.pause.reason if checkpoint.pause else "(no reason recorded)"
        print(f"{token}  graph={checkpoint.graph}  node={checkpoint.paused_node}")
        print(f"    steps={checkpoint.steps}  frontier={checkpoint.frontier}")
        print(f"    waiting on: {reason}")
        if checkpoint.pause and checkpoint.pause.options:
            print(f"    options: {list(checkpoint.pause.options)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-orchestrator", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the example workflow offline")
    run.set_defaults(func=cmd_run)

    graph = sub.add_parser("graph", help="print the example graph")
    graph.add_argument("--json", action="store_true")
    graph.set_defaults(func=cmd_graph)

    trace = sub.add_parser("trace", help="render a saved JSONL trace")
    trace.add_argument("path")
    trace.set_defaults(func=cmd_trace)

    checkpoints = sub.add_parser("checkpoints", help="list paused runs")
    checkpoints.add_argument("directory", nargs="?", default=".checkpoints")
    checkpoints.set_defaults(func=cmd_checkpoints)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
