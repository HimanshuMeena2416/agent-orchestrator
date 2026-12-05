"""Checkpoints.

A run that pauses for human review may wait minutes or days. It cannot live in
a process, so it is written down: state, the pending frontier, the budget
consumed so far, and the visit counts that keep cycle limits honest across the
pause.

JSON on disk by default. The interface is three methods, so swapping in Redis
or Postgres is a class, not a refactor.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from orchestrator.errors import CheckpointError
from orchestrator.types import PauseRequest, Usage, new_id


@dataclass(slots=True)
class Checkpoint:
    """Everything needed to continue a paused run."""

    token: str
    run_id: str
    graph: str
    state: dict[str, Any]
    frontier: list[str]
    steps: int
    usage: Usage
    visits: dict[str, int]
    pause: PauseRequest | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    paused_node: str = ""

    @classmethod
    def create(cls, **kwargs: Any) -> Checkpoint:
        return cls(token=new_id("ck"), **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "run_id": self.run_id,
            "graph": self.graph,
            "state": self.state,
            "frontier": self.frontier,
            "steps": self.steps,
            "usage": self.usage.as_dict(),
            "visits": self.visits,
            "pause": self.pause.as_dict() if self.pause else None,
            "history": self.history,
            "paused_node": self.paused_node,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Checkpoint:
        raw_usage = payload.get("usage") or {}
        pause = payload.get("pause")
        return cls(
            token=payload["token"],
            run_id=payload["run_id"],
            graph=payload.get("graph", ""),
            state=payload.get("state") or {},
            frontier=list(payload.get("frontier") or []),
            steps=int(payload.get("steps", 0)),
            usage=Usage(
                prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
                completion_tokens=int(raw_usage.get("completion_tokens", 0)),
                cost_usd=float(raw_usage.get("cost_usd", 0.0)),
                tool_calls=int(raw_usage.get("tool_calls", 0)),
                model_calls=int(raw_usage.get("model_calls", 0)),
            ),
            visits={k: int(v) for k, v in (payload.get("visits") or {}).items()},
            pause=(
                PauseRequest(
                    reason=pause.get("reason", ""),
                    options=tuple(pause.get("options") or ()),
                    payload=pause.get("payload") or {},
                )
                if pause
                else None
            ),
            history=list(payload.get("history") or []),
            paused_node=payload.get("paused_node", ""),
        )


@runtime_checkable
class CheckpointStore(Protocol):
    def save(self, checkpoint: Checkpoint) -> str: ...
    def load(self, token: str) -> Checkpoint: ...
    def delete(self, token: str) -> None: ...
    def list_tokens(self) -> list[str]: ...


class MemoryCheckpointStore:
    """In-process store. Fine for tests; useless across a restart."""

    def __init__(self) -> None:
        self._items: dict[str, Checkpoint] = {}

    def save(self, checkpoint: Checkpoint) -> str:
        self._items[checkpoint.token] = checkpoint
        return checkpoint.token

    def load(self, token: str) -> Checkpoint:
        found = self._items.get(token)
        if found is None:
            raise CheckpointError(f"no checkpoint with token {token!r}")
        return found

    def delete(self, token: str) -> None:
        self._items.pop(token, None)

    def list_tokens(self) -> list[str]:
        return sorted(self._items)

    def __len__(self) -> int:
        return len(self._items)


class FileCheckpointStore:
    """One JSON file per checkpoint, readable with ``cat``.

    A pause is a human-facing event, so a human-readable checkpoint is worth
    more than a compact one.
    """

    def __init__(self, directory: str | Path = ".checkpoints") -> None:
        self.directory = Path(directory)

    def _path(self, token: str) -> Path:
        if "/" in token or "\\" in token or token.startswith("."):
            raise CheckpointError(f"unsafe checkpoint token {token!r}")
        return self.directory / f"{token}.json"

    def save(self, checkpoint: Checkpoint) -> str:
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = checkpoint.to_dict()
        try:
            text = json.dumps(payload, indent=2)
        except (TypeError, ValueError) as exc:
            raise CheckpointError(
                f"run state is not JSON-serialisable, so this run cannot be "
                f"paused: {exc}"
            ) from exc
        self._path(checkpoint.token).write_text(text, encoding="utf-8")
        return checkpoint.token

    def load(self, token: str) -> Checkpoint:
        path = self._path(token)
        if not path.exists():
            raise CheckpointError(f"no checkpoint at {path}")
        try:
            return Checkpoint.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, KeyError) as exc:
            raise CheckpointError(f"{path} is not a valid checkpoint: {exc}") from exc

    def delete(self, token: str) -> None:
        self._path(token).unlink(missing_ok=True)

    def list_tokens(self) -> list[str]:
        if not self.directory.exists():
            return []
        return sorted(p.stem for p in self.directory.glob("*.json"))


__all__ = [
    "Checkpoint",
    "CheckpointStore",
    "FileCheckpointStore",
    "MemoryCheckpointStore",
]
