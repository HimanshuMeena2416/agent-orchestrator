"""Core types.

Two decisions shape everything else:

1. **Nodes return writes; they do not mutate state.** A handler produces a
   ``NodeResult`` describing what it wants to change. The runner applies those
   writes at a barrier, in a deterministic order, after every node in the step
   has finished. That is what makes parallel execution reproducible and makes
   write conflicts detectable instead of silent.

2. **A pause is a return value, not a blocking call.** Human review is
   expressed by returning a ``PauseRequest``. The runner checkpoints and
   returns; a later ``resume`` continues. An orchestrator that blocks on
   ``input()`` cannot be deployed anywhere.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


def new_id(prefix: str) -> str:
    """A random id, for per-execution identifiers only: runs, spans, tokens.

    Never for anything that ends up in run **state**. A random id there makes
    two otherwise identical runs produce different state -- which is exactly
    the property this runtime claims to have.
    """
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def stable_id(prefix: str, *parts: object) -> str:
    """A content-derived id: same inputs, same id, on any machine.

    Used for anything stored in state. It also makes re-planning idempotent --
    the same plan yields the same task ids, so a replan can be diffed against
    the previous one instead of looking entirely new.
    """
    blob = "\x1f".join(str(part) for part in parts)
    return f"{prefix}_{hashlib.sha256(blob.encode('utf-8')).hexdigest()[:12]}"


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"
    EXHAUSTED = "exhausted"   # a budget ran out; partial results are kept
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in (
            RunStatus.COMPLETED,
            RunStatus.FAILED,
            RunStatus.EXHAUSTED,
            RunStatus.CANCELLED,
        )


@dataclass(frozen=True, slots=True)
class Usage:
    """What a step consumed. Summed up the span tree."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    tool_calls: int = 0
    model_calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.cost_usd + other.cost_usd,
            self.tool_calls + other.tool_calls,
            self.model_calls + other.model_calls,
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "tool_calls": self.tool_calls,
            "model_calls": self.model_calls,
        }


@dataclass(frozen=True, slots=True)
class PauseRequest:
    """A node asking for a human decision.

    ``options`` is advisory: it tells whoever reviews what answers the graph
    knows how to act on. ``payload`` carries whatever the reviewer needs to see.
    """

    reason: str
    options: tuple[str, ...] = ()
    payload: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "options": list(self.options),
            "payload": self.payload,
        }


@dataclass(slots=True)
class NodeResult:
    """What a node hands back.

    Parameters
    ----------
    writes:
        State keys to set. Applied at the step barrier, never during the node.
    goto:
        Override the graph's edges and jump to these nodes. Use sparingly --
        a graph whose control flow lives in its handlers is not a graph.
    pause:
        Stop the run for human input.
    halt:
        Finish the run successfully now, ignoring any remaining frontier.
    """

    writes: dict[str, Any] = field(default_factory=dict)
    goto: tuple[str, ...] | None = None
    pause: PauseRequest | None = None
    halt: bool = False
    usage: Usage = field(default_factory=Usage)
    note: str = ""

    @classmethod
    def ok(cls, **writes: Any) -> NodeResult:
        return cls(writes=writes)

    @classmethod
    def jump(cls, *nodes: str, **writes: Any) -> NodeResult:
        return cls(writes=writes, goto=tuple(nodes))

    @classmethod
    def finish(cls, **writes: Any) -> NodeResult:
        return cls(writes=writes, halt=True)

    @classmethod
    def ask_human(
        cls,
        reason: str,
        *,
        options: tuple[str, ...] = (),
        payload: dict[str, Any] | None = None,
        **writes: Any,
    ) -> NodeResult:
        return cls(
            writes=writes,
            pause=PauseRequest(reason=reason, options=options, payload=payload or {}),
        )


@dataclass(slots=True)
class StepRecord:
    """One node execution, for the trace and for debugging a run after it ends."""

    step: int
    node: str
    status: str
    attempts: int = 1
    duration_ms: float = 0.0
    error: str | None = None
    note: str = ""
    writes: tuple[str, ...] = ()
    usage: Usage = field(default_factory=Usage)

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "node": self.node,
            "status": self.status,
            "attempts": self.attempts,
            "duration_ms": round(self.duration_ms, 2),
            "error": self.error,
            "note": self.note,
            "writes": list(self.writes),
            "usage": self.usage.as_dict(),
        }


@dataclass(slots=True)
class RunOutcome:
    """The result of a run.

    ``state`` is always populated, including on failure, exhaustion and pause:
    partial work is the normal case in a multi-agent system and throwing it
    away makes the system impossible to operate.
    """

    run_id: str
    status: RunStatus
    state: dict[str, Any] = field(default_factory=dict)
    history: list[StepRecord] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    steps: int = 0
    duration_ms: float = 0.0
    error: str | None = None
    pause: PauseRequest | None = None
    resume_token: str | None = None
    visits: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status is RunStatus.COMPLETED

    def get(self, key: str, default: Any = None) -> Any:
        return self.state.get(key, default)

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status.value,
            "steps": self.steps,
            "duration_ms": round(self.duration_ms, 2),
            "usage": self.usage.as_dict(),
            "error": self.error,
            "pause": self.pause.as_dict() if self.pause else None,
            "resume_token": self.resume_token,
            "visits": dict(sorted(self.visits.items())),
            "state": self.state,
            "history": [record.as_dict() for record in self.history],
        }


@dataclass(frozen=True, slots=True)
class Task:
    """A unit of work an agent can be handed."""

    task_id: str
    description: str
    kind: str = "generic"
    inputs: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()

    @classmethod
    def create(cls, description: str, *, index: int = 0, **kwargs: Any) -> Task:
        """Build a task with a **content-derived** id.

        ``index`` disambiguates two tasks in one plan that share a
        description. A random id here was a real bug: it put a fresh uuid into
        run state, so running the same workflow twice produced different state
        and the determinism guarantee was false in precisely the place it was
        advertised. CI caught it; the local suite had not been comparing full
        state.
        """
        return cls(
            task_id=stable_id(
                "task", index, kwargs.get("kind", "generic"), description
            ),
            description=description,
            **kwargs,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "description": self.description,
            "kind": self.kind,
            "inputs": self.inputs,
            "depends_on": list(self.depends_on),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Task:
        return cls(
            task_id=data.get("task_id")
            or stable_id("task", 0, data.get("kind", "generic"), data["description"]),
            description=data["description"],
            kind=data.get("kind", "generic"),
            inputs=data.get("inputs") or {},
            depends_on=tuple(data.get("depends_on") or ()),
        )


def now_ms() -> float:
    return time.perf_counter() * 1000


__all__ = [
    "NodeResult",
    "PauseRequest",
    "RunOutcome",
    "RunStatus",
    "StepRecord",
    "Task",
    "Usage",
    "new_id",
    "now_ms",
    "stable_id",
]
