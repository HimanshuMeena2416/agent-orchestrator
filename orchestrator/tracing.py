"""Tracing.

When a multi-agent run produces the wrong answer, the question is never "what
was the output" -- it is "which agent decided that, from what, and what did it
cost". A flat log cannot answer that. A span tree can.

Spans nest: run → node → model call / tool call. Each carries its own duration
and usage, and ``Tracer.tree()`` renders the whole thing with per-span timings
and the aggregated cost of each subtree.

Deliberately not OpenTelemetry. The exporter writes JSONL, which is trivially
convertible, and the tree renderer is what you actually read at 2am.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orchestrator.types import Usage, new_id


@dataclass(slots=True)
class Span:
    span_id: str
    name: str
    kind: str                       # run | node | model | tool | retry
    parent_id: str | None = None
    started_at: float = field(default_factory=time.perf_counter)
    ended_at: float | None = None
    status: str = "running"
    error: str | None = None
    usage: Usage = field(default_factory=Usage)
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.perf_counter()
        return (end - self.started_at) * 1000

    def finish(
        self,
        *,
        status: str = "ok",
        error: str | None = None,
        usage: Usage | None = None,
        **attributes: Any,
    ) -> None:
        self.ended_at = time.perf_counter()
        self.status = status
        self.error = error
        if usage is not None:
            self.usage = usage
        self.attributes.update(attributes)

    def as_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "kind": self.kind,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 2),
            "error": self.error,
            "usage": self.usage.as_dict(),
            "attributes": self.attributes,
        }


class Tracer:
    """Collects spans for one run.

    Not thread-safe and does not need to be: the runtime is asyncio, and spans
    are opened and closed from the same task.
    """

    def __init__(self, *, run_id: str | None = None, enabled: bool = True) -> None:
        self.run_id = run_id or new_id("run")
        self.enabled = enabled
        self.spans: list[Span] = []
        self._stack: list[str] = []

    # ------------------------------------------------------------ recording

    def start(self, name: str, kind: str, **attributes: Any) -> Span:
        span = Span(
            span_id=new_id("span"),
            name=name,
            kind=kind,
            parent_id=self._stack[-1] if self._stack else None,
            attributes=dict(attributes),
        )
        if self.enabled:
            self.spans.append(span)
        self._stack.append(span.span_id)
        return span

    def end(self, span: Span, **kwargs: Any) -> None:
        span.finish(**kwargs)
        # Pop defensively: an exception between start and end must not corrupt
        # the stack for the rest of the run.
        if self._stack and self._stack[-1] == span.span_id:
            self._stack.pop()
        elif span.span_id in self._stack:  # pragma: no cover - defensive
            index = self._stack.index(span.span_id)
            del self._stack[index:]

    # -------------------------------------------------------------- queries

    def children_of(self, span_id: str | None) -> list[Span]:
        return [s for s in self.spans if s.parent_id == span_id]

    def total_usage(self) -> Usage:
        """Sum only leaf-ish usage.

        A node span carries its own usage *and* contains model/tool spans that
        carry theirs. Summing everything would double count, so only spans that
        recorded usage directly and have no usage-bearing children are counted.
        """
        bearing = {s.span_id for s in self.spans if _bears_usage(s.usage)}
        total = Usage()
        for span in self.spans:
            if span.span_id not in bearing:
                continue
            if any(child.span_id in bearing for child in self.children_of(span.span_id)):
                continue
            total = total + span.usage
        return total

    def by_kind(self, kind: str) -> list[Span]:
        return [s for s in self.spans if s.kind == kind]

    def slowest(self, n: int = 5) -> list[Span]:
        return sorted(self.spans, key=lambda s: -s.duration_ms)[:n]

    # --------------------------------------------------------------- output

    def tree(self, *, show_usage: bool = True) -> str:
        """Render the span tree, deepest cost first in reading order."""
        lines: list[str] = []

        def walk(span: Span, prefix: str, last: bool) -> None:
            connector = "└─ " if last else "├─ "
            mark = {
                "ok": "",
                "error": " ✗",
                "running": " …",
                "paused": " ⏸ waiting on a human",
                "cancelled": " ⊘",
                "exhausted": " ⏱ budget spent",
            }.get(span.status, "")
            label = f"{prefix}{connector}{span.name} [{span.kind}]{mark}"
            detail = f"{span.duration_ms:.1f}ms"
            if show_usage and (span.usage.total_tokens or span.usage.cost_usd):
                detail += (
                    f"  {span.usage.total_tokens}tok"
                    f"  ${span.usage.cost_usd:.6f}"
                )
            lines.append(f"{label}  ·  {detail}")
            if span.error:
                lines.append(f"{prefix}{'   ' if last else '│  '}   ! {span.error}")
            children = self.children_of(span.span_id)
            for index, child in enumerate(children):
                walk(
                    child,
                    prefix + ("   " if last else "│  "),
                    index == len(children) - 1,
                )

        roots = self.children_of(None)
        for index, root in enumerate(roots):
            walk(root, "", index == len(roots) - 1)
        return "\n".join(lines)

    def to_jsonl(self) -> str:
        return "\n".join(
            json.dumps({"run_id": self.run_id, **span.as_dict()}) for span in self.spans
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_jsonl() + "\n", encoding="utf-8")

    def summary(self) -> dict[str, Any]:
        usage = self.total_usage()
        return {
            "run_id": self.run_id,
            "spans": len(self.spans),
            "nodes": len(self.by_kind("node")),
            "model_calls": len(self.by_kind("model")),
            "tool_calls": len(self.by_kind("tool")),
            "errors": sum(1 for s in self.spans if s.status == "error"),
            # Counted from usage as well as from spans: a handler that calls a
            # model without call_model records usage but opens no span, and a
            # summary that reported 0 next to a non-zero token count would be
            # worse than no summary.
            "model_calls_recorded": usage.model_calls,
            "usage": usage.as_dict(),
        }

    def __iter__(self) -> Iterator[Span]:
        return iter(self.spans)

    def __len__(self) -> int:
        return len(self.spans)


def _bears_usage(usage: Usage) -> bool:
    """Whether a span recorded any usage at all.

    Every field counts, not only tokens and cost: a tool span records
    ``tool_calls`` and nothing else, and testing only tokens silently dropped
    every tool call from the total.
    """
    return bool(
        usage.total_tokens or usage.cost_usd or usage.tool_calls or usage.model_calls
    )


__all__ = ["Span", "Tracer"]
