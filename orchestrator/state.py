"""Shared state.

A blackboard: one dictionary every node can read and propose writes to. The
important part is *how* writes land.

Nodes never mutate it. They return writes, and the runner applies them at a
barrier once every node in the step has finished, in a deterministic order.
Two consequences, both of which you want:

* **Reproducibility.** Running three agents in parallel produces the same final
  state every time, regardless of which finished first.
* **Conflict detection.** Two nodes writing the same key in the same step is a
  design error in the graph, and it is reported rather than resolved by
  coin-flip.

Reducers exist for the cases where concurrent writes to one key are *intended*
-- a list of findings several researchers all append to -- so that intent has
to be declared instead of assumed.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from orchestrator.errors import StateConflict

Reducer = Callable[[Any, Any], Any]


def append_reducer(existing: Any, incoming: Any) -> list:
    """Concatenate into a list. The usual choice for fan-out results."""
    if isinstance(existing, list):
        base = list(existing)
    else:
        base = [] if existing is None else [existing]
    if isinstance(incoming, list):
        base.extend(incoming)
    else:
        base.append(incoming)
    return base


def merge_reducer(existing: Any, incoming: Any) -> dict:
    """Shallow dict merge; incoming wins on a key collision."""
    base = dict(existing) if isinstance(existing, dict) else {}
    if isinstance(incoming, dict):
        base.update(incoming)
    return base


def add_reducer(existing: Any, incoming: Any) -> float:
    return (existing or 0) + (incoming or 0)


def max_reducer(existing: Any, incoming: Any) -> Any:
    return incoming if existing is None else max(existing, incoming)


#: Reducers available by name, so a graph can be declared in JSON/YAML.
REDUCERS: dict[str, Reducer] = {
    "append": append_reducer,
    "merge": merge_reducer,
    "add": add_reducer,
    "max": max_reducer,
}


@dataclass(slots=True)
class Blackboard:
    """The run's state.

    ``reducers`` maps a key to the function used when more than one writer
    touches it in a single step. A key with no reducer and two writers raises
    :class:`StateConflict`.
    """

    data: dict[str, Any] = field(default_factory=dict)
    reducers: dict[str, Reducer] = field(default_factory=dict)
    version: int = 0

    # ------------------------------------------------------------- reading

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def require(self, key: str) -> Any:
        """Read a key that must be there.

        A missing key here almost always means the graph ran nodes in the wrong
        order, so the message names the keys that *are* present.
        """
        if key not in self.data:
            raise KeyError(
                f"state key {key!r} is not set; available: "
                f"{', '.join(sorted(self.data)) or 'none'}"
            )
        return self.data[key]

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def __getitem__(self, key: str) -> Any:
        return self.require(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def snapshot(self) -> dict[str, Any]:
        """A deep copy, so a caller cannot mutate the live state by accident."""
        return copy.deepcopy(self.data)

    # ------------------------------------------------------------- writing

    def set_reducer(self, key: str, reducer: Reducer | str) -> None:
        resolved = REDUCERS[reducer] if isinstance(reducer, str) else reducer
        self.reducers[key] = resolved

    def apply(self, writes: dict[str, Any], *, writer: str = "") -> tuple[str, ...]:
        """Apply one node's writes. Returns the keys touched."""
        return self.apply_batch({writer or "?": writes})

    def apply_batch(self, batch: dict[str, dict[str, Any]]) -> tuple[str, ...]:
        """Apply several nodes' writes as one atomic, ordered barrier.

        ``batch`` maps node name to its writes. Nodes are processed in sorted
        name order so the outcome does not depend on completion order.
        """
        writers_by_key: dict[str, list[str]] = {}
        for writer in sorted(batch):
            for key in batch[writer]:
                writers_by_key.setdefault(key, []).append(writer)

        # Refuse the whole barrier before changing anything, so a conflict
        # never leaves state half-applied.
        for key, writers in writers_by_key.items():
            if len(writers) > 1 and key not in self.reducers:
                raise StateConflict(key, writers)

        touched: list[str] = []
        for writer in sorted(batch):
            for key, value in batch[writer].items():
                reducer = self.reducers.get(key)
                if reducer is not None and key in self.data:
                    self.data[key] = reducer(self.data[key], value)
                elif reducer is not None:
                    self.data[key] = reducer(None, value)
                else:
                    self.data[key] = value
                touched.append(key)

        self.version += 1
        # Deduplicate while keeping first-seen order.
        seen: set[str] = set()
        return tuple(k for k in touched if not (k in seen or seen.add(k)))

    # --------------------------------------------------------- persistence

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "data": self.data,
            "reducers": sorted(self.reducers),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Blackboard:
        board = cls(
            data=dict(payload.get("data") or {}),
            version=int(payload.get("version", 0)),
        )
        for key in payload.get("reducers") or []:
            if key in REDUCERS:  # pragma: no cover - defensive
                board.set_reducer(key, key)
        return board

    def is_serialisable(self) -> tuple[bool, str]:
        """Check the state can be checkpointed.

        Worth doing explicitly: discovering that a node stashed a socket in
        state at the moment you try to pause for human review is the worst
        possible time to find out.
        """
        try:
            json.dumps(self.data)
        except (TypeError, ValueError) as exc:
            return False, str(exc)
        return True, ""


__all__ = [
    "Blackboard",
    "REDUCERS",
    "Reducer",
    "add_reducer",
    "append_reducer",
    "max_reducer",
    "merge_reducer",
]
