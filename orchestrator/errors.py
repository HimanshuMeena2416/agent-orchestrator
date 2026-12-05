"""Error taxonomy.

The distinction that matters to a multi-agent runtime is not what went wrong
but *who should decide what happens next*: the retry policy, the graph, the
budget, or a human.
"""

from __future__ import annotations


class OrchestratorError(Exception):
    """Base class."""


class GraphError(OrchestratorError):
    """The graph itself is malformed. Raised at compile time, never mid-run."""


class NodeError(OrchestratorError):
    """A node's handler failed.

    ``retryable`` is what the runner consults. A node that failed because a
    network call timed out should be retried; one that failed because its
    inputs were nonsense should not, and retrying it only burns budget.
    """

    def __init__(
        self, message: str, *, node: str = "", retryable: bool = True
    ) -> None:
        super().__init__(message)
        self.message = message
        self.node = node
        self.retryable = retryable


class ToolError(OrchestratorError):
    """A tool call failed."""

    def __init__(self, message: str, *, tool: str = "", retryable: bool = True) -> None:
        super().__init__(message)
        self.message = message
        self.tool = tool
        self.retryable = retryable


class ToolNotFound(ToolError):
    def __init__(self, name: str, available: list[str]) -> None:
        super().__init__(
            f"no tool named {name!r}; registered: {', '.join(sorted(available)) or 'none'}",
            tool=name,
            retryable=False,
        )


class ToolValidationError(ToolError):
    """Arguments did not match the tool's declared schema.

    Never retryable: the same arguments will fail the same way. The agent has
    to be told what was wrong so it can send different ones.
    """

    def __init__(self, tool: str, problems: list[str]) -> None:
        super().__init__(
            f"{tool}: invalid arguments: " + "; ".join(problems),
            tool=tool,
            retryable=False,
        )
        self.problems = problems


class ToolPermissionError(ToolError):
    """The caller does not hold the scopes the tool requires.

    An orchestrator without this is one prompt injection away from an agent
    calling whatever it likes.
    """

    def __init__(self, tool: str, required: set[str], granted: set[str]) -> None:
        missing = sorted(required - granted)
        super().__init__(
            f"{tool} requires scope(s) {missing}; caller holds {sorted(granted) or 'none'}",
            tool=tool,
            retryable=False,
        )
        self.missing = missing


class ToolTimeout(ToolError):
    def __init__(self, tool: str, timeout_s: float) -> None:
        super().__init__(f"{tool} exceeded its {timeout_s}s timeout", tool=tool)


class BudgetExhausted(OrchestratorError):
    """A budget ran out.

    Not a failure of the work: whatever finished before this point is still
    valuable, so the runner returns partial results rather than discarding
    them.
    """

    def __init__(self, kind: str, limit: float, used: float) -> None:
        super().__init__(
            f"{kind} budget exhausted: used {used:g} of {limit:g}"
        )
        self.kind = kind
        self.limit = limit
        self.used = used


class StateConflict(OrchestratorError):
    """Two nodes running in parallel wrote the same key.

    Silently picking a winner here is how a multi-agent system becomes
    irreproducible, so this is loud by default.
    """

    def __init__(self, key: str, writers: list[str]) -> None:
        super().__init__(
            f"concurrent writes to state key {key!r} by {', '.join(sorted(writers))}"
        )
        self.key = key
        self.writers = writers


class CheckpointError(OrchestratorError):
    """A run could not be saved or restored."""


class Cancelled(OrchestratorError):
    """The run was cancelled from outside."""


__all__ = [
    "BudgetExhausted",
    "Cancelled",
    "CheckpointError",
    "GraphError",
    "NodeError",
    "OrchestratorError",
    "StateConflict",
    "ToolError",
    "ToolNotFound",
    "ToolPermissionError",
    "ToolTimeout",
    "ToolValidationError",
]
