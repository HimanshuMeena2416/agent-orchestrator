"""agent-orchestrator: a deterministic runtime for multi-agent workflows.

Agents are node handlers. Control flow lives in a graph, effects live in the
runner, and that separation is what makes budgets, reproducible parallelism,
human-in-the-loop pauses and a readable trace possible at all.
"""

from orchestrator.agents import (
    AgentConfig,
    Critic,
    Critique,
    Planner,
    Router,
    Worker,
    tasks_from_state,
)
from orchestrator.budget import Budget, BudgetTracker
from orchestrator.checkpoint import (
    Checkpoint,
    FileCheckpointStore,
    MemoryCheckpointStore,
)
from orchestrator.errors import (
    BudgetExhausted,
    GraphError,
    NodeError,
    OrchestratorError,
    StateConflict,
    ToolError,
    ToolPermissionError,
    ToolValidationError,
)
from orchestrator.graph import JOIN_ALL, JOIN_ANY, Edge, Graph, Node
from orchestrator.models import (
    Model,
    ModelReply,
    OpenAIModel,
    Rule,
    ScriptedModel,
    SequenceModel,
)
from orchestrator.runner import NodeContext, Runner, run_sync
from orchestrator.state import REDUCERS, Blackboard
from orchestrator.tools import Tool, ToolRegistry, ToolResult, tool
from orchestrator.tracing import Span, Tracer
from orchestrator.types import (
    NodeResult,
    PauseRequest,
    RunOutcome,
    RunStatus,
    StepRecord,
    Task,
    Usage,
)

__version__ = "0.1.0"

__all__ = [
    "AgentConfig",
    "Blackboard",
    "Budget",
    "BudgetExhausted",
    "BudgetTracker",
    "Checkpoint",
    "Critic",
    "Critique",
    "Edge",
    "FileCheckpointStore",
    "Graph",
    "GraphError",
    "JOIN_ALL",
    "JOIN_ANY",
    "MemoryCheckpointStore",
    "Model",
    "ModelReply",
    "Node",
    "NodeContext",
    "NodeError",
    "NodeResult",
    "OpenAIModel",
    "OrchestratorError",
    "PauseRequest",
    "Planner",
    "REDUCERS",
    "Router",
    "Rule",
    "RunOutcome",
    "RunStatus",
    "Runner",
    "ScriptedModel",
    "SequenceModel",
    "Span",
    "StateConflict",
    "StepRecord",
    "Task",
    "Tool",
    "ToolError",
    "ToolPermissionError",
    "ToolRegistry",
    "ToolResult",
    "ToolValidationError",
    "Tracer",
    "Usage",
    "Worker",
    "__version__",
    "run_sync",
    "tasks_from_state",
    "tool",
]
