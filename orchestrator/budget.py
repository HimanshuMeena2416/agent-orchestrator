"""Budgets.

The characteristic failure of an agent system is not a crash, it is a loop that
costs money. A planner that keeps replanning, a critic that never approves, a
worker that retries forever: none of these raise an exception, and all of them
are unbounded without this file.

Four independent limits, because runs escape in four different ways:

* **steps** — node executions. Catches the cycle that never converges.
* **wall clock** — catches the run that is slow rather than looping.
* **tokens** — catches the run that stays inside its step count while each step
  grows.
* **cost** — the one anyone outside engineering actually cares about.

Every limit is checked *before* work is dispatched, because a budget enforced
afterwards has already been exceeded.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from orchestrator.errors import BudgetExhausted
from orchestrator.types import Usage


@dataclass(frozen=True, slots=True)
class Budget:
    """``0`` or ``None`` disables a limit."""

    max_steps: int = 50
    max_seconds: float = 300.0
    max_tokens: int = 0
    max_cost_usd: float = 0.0
    #: Per-node visit cap. The cheapest possible cycle breaker, and the one
    #: that catches a two-node ping-pong that the global step limit would only
    #: catch much later and much more expensively.
    max_node_visits: int = 8


@dataclass(slots=True)
class BudgetTracker:
    """Live consumption against a :class:`Budget`."""

    budget: Budget = field(default_factory=Budget)
    steps: int = 0
    usage: Usage = field(default_factory=Usage)
    visits: dict[str, int] = field(default_factory=dict)
    started_at: float = field(default_factory=time.monotonic)

    # -------------------------------------------------------------- queries

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_at

    def visits_of(self, node: str) -> int:
        return self.visits.get(node, 0)

    def would_exceed_visits(self, node: str) -> bool:
        cap = self.budget.max_node_visits
        return cap > 0 and self.visits_of(node) >= cap

    def remaining(self) -> dict[str, float | None]:
        b = self.budget
        return {
            "steps": (b.max_steps - self.steps) if b.max_steps > 0 else None,
            "seconds": round(b.max_seconds - self.elapsed_s, 3) if b.max_seconds > 0 else None,
            "tokens": (b.max_tokens - self.usage.total_tokens) if b.max_tokens > 0 else None,
            "cost_usd": (
                round(b.max_cost_usd - self.usage.cost_usd, 6) if b.max_cost_usd > 0 else None
            ),
        }

    # --------------------------------------------------------------- checks

    def check(self) -> None:
        """Raise if any limit is spent. Called before dispatching a step."""
        b = self.budget
        if b.max_steps > 0 and self.steps >= b.max_steps:
            raise BudgetExhausted("steps", b.max_steps, self.steps)
        if b.max_seconds > 0 and self.elapsed_s >= b.max_seconds:
            raise BudgetExhausted("time", b.max_seconds, round(self.elapsed_s, 3))
        if b.max_tokens > 0 and self.usage.total_tokens >= b.max_tokens:
            raise BudgetExhausted("tokens", b.max_tokens, self.usage.total_tokens)
        if b.max_cost_usd > 0 and self.usage.cost_usd >= b.max_cost_usd:
            raise BudgetExhausted("cost", b.max_cost_usd, round(self.usage.cost_usd, 6))

    def exhausted(self) -> str | None:
        """Non-raising form, for reporting."""
        try:
            self.check()
        except BudgetExhausted as exc:
            return exc.kind
        return None

    # -------------------------------------------------------------- updates

    def record_step(self, node: str, usage: Usage | None = None) -> None:
        self.steps += 1
        self.visits[node] = self.visits_of(node) + 1
        if usage is not None:
            self.usage = self.usage + usage

    def record_usage(self, usage: Usage) -> None:
        self.usage = self.usage + usage

    def as_dict(self) -> dict[str, object]:
        return {
            "steps": self.steps,
            "elapsed_s": round(self.elapsed_s, 3),
            "usage": self.usage.as_dict(),
            "visits": dict(sorted(self.visits.items())),
            "remaining": self.remaining(),
        }


__all__ = ["Budget", "BudgetTracker"]
