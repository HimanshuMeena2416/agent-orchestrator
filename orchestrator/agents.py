"""Agents.

An agent here is a *node handler with a prompt* -- nothing more. It reads
state, calls a model, maybe calls tools, and returns writes. It does not own
control flow, does not decide what runs next, and cannot mutate shared state.

That restraint is the design. The popular alternative -- agents that call each
other directly -- produces a system with no single place to enforce a budget,
no reproducible ordering, and no way to pause for a human. Keeping control flow
in the graph and effects in the runner is what makes those properties possible
at all.

Four roles, enough to express the pattern that actually works:

``Planner``   goal           → list of subtasks
``Worker``    subtask        → result, with tools
``Critic``    result         → approve / revise, with reasons
``Router``    state          → which branch to take
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from orchestrator.models import Model, ModelReply, parse_json
from orchestrator.runner import NodeContext
from orchestrator.types import NodeResult, Task

PLANNER_SYSTEM = """You decompose a goal into a short, ordered list of concrete subtasks.

Reply with JSON only:
{"tasks": [{"description": "...", "kind": "research|write|verify"}]}

Rules:
- At most <<max_tasks>> tasks. Fewer is better.
- Each task must be independently actionable and worth a step of its own.
- Do not include a task for reviewing the final result; that happens anyway."""

WORKER_SYSTEM = """You carry out one subtask and report the result.

Use only the information given to you and the output of any tools you call.
State plainly when something cannot be determined from what you have. Do not
speculate, and do not pad the answer."""

CRITIC_SYSTEM = """You review work against its goal and decide whether it is acceptable.

Reply with JSON only:
{"verdict": "approve"|"revise", "reasons": ["..."], "severity": "minor"|"major"}

Approve when the work answers the goal, even if it could be more polished.
Ask for a revision only when something is wrong, missing, or unsupported, and
say specifically what. A critic that never approves is a broken critic."""


def render(template: str, **values: Any) -> str:
    """Substitute ``<<name>>`` placeholders in a prompt.

    Not ``str.format``. Every one of these prompts contains a JSON example, and
    ``format`` reads ``{"verdict": ...}`` as a field reference -- which fails
    with a KeyError whose message is the JSON key, at runtime, inside an agent.
    A delimiter that cannot occur in JSON removes the whole class of bug.
    """
    out = template
    for key, value in values.items():
        out = out.replace(f"<<{key}>>", str(value))
    return out


@dataclass(slots=True)
class AgentConfig:
    max_tokens: int = 1024
    max_tasks: int = 5
    #: Hard ceiling on draft→critique→revise cycles. Without it, a critic that
    #: is never satisfied is an unbounded bill.
    max_revisions: int = 2


class Planner:
    """Turns a goal into subtasks.

    A malformed reply falls back to treating the goal itself as a single task
    rather than failing the run: one unplanned attempt is more useful than
    none, and the critic still gets to judge the result.
    """

    def __init__(
        self,
        model: Model,
        *,
        goal_key: str = "goal",
        output_key: str = "tasks",
        config: AgentConfig | None = None,
        system: str = PLANNER_SYSTEM,
    ) -> None:
        self.model = model
        self.goal_key = goal_key
        self.output_key = output_key
        self.config = config or AgentConfig()
        self.system = system

    async def __call__(self, context: NodeContext) -> NodeResult:
        goal = context.require(self.goal_key)
        reply = await context.call_model(
            self.model,
            render(self.system, max_tasks=self.config.max_tasks),
            f"Goal: {goal}",
            max_tokens=self.config.max_tokens,
        )

        parsed = reply.json(default=None)
        tasks = _coerce_tasks(parsed, self.config.max_tasks)
        note = f"planned {len(tasks)} task(s)"

        if not tasks:
            tasks = [Task.create(str(goal), kind="generic")]
            note = "planner reply was unusable; falling back to the goal as one task"

        return NodeResult(
            writes={self.output_key: [t.as_dict() for t in tasks]},
            note=note,
        )


def _coerce_tasks(parsed: Any, limit: int) -> list[Task]:
    """Accept the shapes models actually produce.

    ``{"tasks": [...]}``, a bare list, or a list of strings. Being liberal here
    saves a retry; being liberal about *content* would not, so anything without
    a usable description is dropped.
    """
    if isinstance(parsed, dict):
        raw = parsed.get("tasks")
    elif isinstance(parsed, list):
        raw = parsed
    else:
        raw = None
    if not isinstance(raw, list):
        return []

    tasks: list[Task] = []
    for index, item in enumerate(raw[:limit]):
        if isinstance(item, str) and item.strip():
            tasks.append(Task.create(item.strip(), index=index))
        elif isinstance(item, dict):
            description = str(item.get("description") or item.get("task") or "").strip()
            if description:
                tasks.append(
                    Task.create(
                        description,
                        index=index,
                        kind=str(item.get("kind", "generic")),
                    )
                )
    return tasks


class Worker:
    """Executes one subtask, optionally using tools.

    The tool loop is bounded by ``max_tool_calls``, and the bound is reported
    to the model in the prompt. An agent that is told its budget stops asking
    for more.
    """

    def __init__(
        self,
        model: Model,
        *,
        task_key: str = "task",
        output_key: str = "result",
        context_keys: Sequence[str] = (),
        tool_names: Sequence[str] = (),
        max_tool_calls: int = 3,
        config: AgentConfig | None = None,
        system: str = WORKER_SYSTEM,
    ) -> None:
        self.model = model
        self.task_key = task_key
        self.output_key = output_key
        self.context_keys = tuple(context_keys)
        self.tool_names = tuple(tool_names)
        self.max_tool_calls = max_tool_calls
        self.config = config or AgentConfig()
        self.system = system

    async def __call__(self, context: NodeContext) -> NodeResult:
        task = context.get(self.task_key) or context.get("goal", "")
        description = task.get("description") if isinstance(task, dict) else str(task)

        gathered: list[str] = []
        if self.tool_names:
            gathered = await self._use_tools(context, str(description))

        prompt_parts = [f"Subtask: {description}"]
        for key in self.context_keys:
            value = context.get(key)
            if value:
                prompt_parts.append(f"\n{key}:\n{value}")
        if gathered:
            prompt_parts.append("\nTool output:\n" + "\n".join(gathered))
        if feedback := context.get("critique"):
            prompt_parts.append(f"\nRevise to address this feedback:\n{feedback}")

        reply = await context.call_model(
            self.model, self.system, "\n".join(prompt_parts), max_tokens=self.config.max_tokens
        )

        return NodeResult(
            writes={self.output_key: reply.text.strip()},
            note=(
                f"used {len(gathered)} tool result(s)" if gathered else "no tools used"
            ),
        )

    async def _use_tools(self, context: NodeContext, query: str) -> list[str]:
        gathered: list[str] = []
        for name in self.tool_names[: self.max_tool_calls]:
            result = await context.call_tool(name, {"query": query})
            if result.ok:
                gathered.append(f"[{name}] {result.value}")
            else:
                # Report the failure to the model rather than hiding it: an
                # agent that does not know a lookup failed will answer as if it
                # succeeded.
                gathered.append(f"[{name}] FAILED: {result.error}")
        return gathered


@dataclass(slots=True)
class Critique:
    verdict: str
    reasons: list[str] = field(default_factory=list)
    severity: str = "minor"

    @property
    def approved(self) -> bool:
        return self.verdict == "approve"

    def as_text(self) -> str:
        return "; ".join(self.reasons) or "(no reasons given)"


class Critic:
    """Reviews work and either approves it or asks for a revision.

    Two guards, both learned the hard way:

    * An unparseable verdict **approves**. A critic whose output cannot be read
      must not be able to trap the run in a revision loop.
    * ``max_revisions`` is enforced here, not only by the graph, so the cap
      holds even if someone rewires the edges.
    """

    def __init__(
        self,
        model: Model,
        *,
        goal_key: str = "goal",
        work_key: str = "result",
        config: AgentConfig | None = None,
        system: str = CRITIC_SYSTEM,
        revision_key: str = "revisions",
    ) -> None:
        self.model = model
        self.goal_key = goal_key
        self.work_key = work_key
        self.config = config or AgentConfig()
        self.system = system
        self.revision_key = revision_key

    async def __call__(self, context: NodeContext) -> NodeResult:
        goal = context.get(self.goal_key, "")
        work = context.get(self.work_key, "")
        revisions = int(context.get(self.revision_key, 0) or 0)

        if not str(work).strip():
            return NodeResult(
                writes={"approved": False, "critique": "there is no work to review"},
                note="nothing to review",
            )

        reply = await context.call_model(
            self.model,
            self.system,
            f"Goal: {goal}\n\nWork:\n{work}",
            max_tokens=self.config.max_tokens,
        )
        critique = _coerce_critique(reply)

        if not critique.approved and revisions >= self.config.max_revisions:
            return NodeResult(
                writes={
                    "approved": True,
                    "critique": critique.as_text(),
                    "forced_approval": True,
                    self.revision_key: revisions,
                },
                note=(
                    f"revision cap of {self.config.max_revisions} reached; "
                    f"accepting the current draft and recording the open concerns"
                ),
            )

        writes: dict[str, Any] = {
            "approved": critique.approved,
            "critique": critique.as_text(),
            "severity": critique.severity,
        }
        if not critique.approved:
            writes[self.revision_key] = revisions + 1

        return NodeResult(
            writes=writes,
            note=f"{critique.verdict} ({critique.severity})",
        )


def _coerce_critique(reply: ModelReply) -> Critique:
    parsed = parse_json(reply.text, default=None)
    if isinstance(parsed, dict):
        verdict = str(parsed.get("verdict", "")).strip().lower()
        if verdict in ("approve", "revise"):
            reasons = parsed.get("reasons")
            return Critique(
                verdict=verdict,
                reasons=[str(r) for r in reasons] if isinstance(reasons, list) else [],
                severity=str(parsed.get("severity", "minor")).lower(),
            )

    # Unreadable verdict: approve, and say why. The alternative is a run that
    # cannot terminate because the critic is broken.
    return Critique(
        verdict="approve",
        reasons=["the critic's reply could not be parsed, so the draft was accepted"],
        severity="minor",
    )


class Router:
    """A pure routing node.

    Exists so a branch point is visible in the graph and in the trace. Embedding
    the same decision in an edge condition works, but then nothing in the trace
    records *why* the run went left.
    """

    def __init__(
        self, decide: Callable[[NodeContext], str], *, output_key: str = "route"
    ) -> None:
        self.decide = decide
        self.output_key = output_key

    async def __call__(self, context: NodeContext) -> NodeResult:
        choice = self.decide(context)
        return NodeResult(writes={self.output_key: choice}, note=f"route={choice}")


def tasks_from_state(state_value: Any) -> list[Task]:
    """Rehydrate planner output into :class:`Task` objects."""
    if not isinstance(state_value, list):
        return []
    out: list[Task] = []
    for item in state_value:
        if isinstance(item, dict) and item.get("description"):
            out.append(Task.from_dict(item))
    return out


__all__ = [
    "AgentConfig",
    "render",
    "CRITIC_SYSTEM",
    "Critic",
    "Critique",
    "PLANNER_SYSTEM",
    "Planner",
    "Router",
    "WORKER_SYSTEM",
    "Worker",
    "tasks_from_state",
]
