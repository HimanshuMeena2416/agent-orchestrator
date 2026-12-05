"""Tool registry.

Three things a tool layer must do, all of which are easy to skip and expensive
to skip:

1. **Validate arguments against a declared schema.** Models send wrong types,
   miss required fields and invent parameters. Catching that at the boundary
   turns a traceback inside your tool into a message the agent can act on.

2. **Enforce scopes.** A tool declares what capability it needs
   (``net.read``, ``fs.write``, ``payments.write``); a caller is granted a set.
   Without this, one prompt injection reaches every tool you have registered.

3. **Bound every call in time.** A tool with no timeout is an agent run with no
   timeout.

Tools are also *described* for a model: :meth:`ToolRegistry.describe` emits the
OpenAI/Anthropic function-calling shape, so the schema that validates a call is
the same schema the model was shown. Two sources of truth here is how you get
an agent that confidently calls a parameter that no longer exists.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from orchestrator.errors import (
    ToolError,
    ToolNotFound,
    ToolPermissionError,
    ToolTimeout,
    ToolValidationError,
)
from orchestrator.schema import apply_defaults, validate

Handler = Callable[..., Any] | Callable[..., Awaitable[Any]]


@dataclass(slots=True)
class ToolResult:
    name: str
    ok: bool
    value: Any = None
    error: str | None = None
    duration_ms: float = 0.0
    attempts: int = 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "tool": self.name,
            "ok": self.ok,
            "value": self.value,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 2),
            "attempts": self.attempts,
        }


@dataclass(slots=True)
class Tool:
    """One callable capability."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler
    scopes: frozenset[str] = frozenset()
    timeout_s: float = 10.0
    retries: int = 0
    #: Marks a tool whose effects are visible outside the process. The runtime
    #: never retries one of these on timeout: a payment that timed out may well
    #: have succeeded, and retrying it is worse than failing.
    side_effects: bool = False

    def describe(self) -> dict[str, Any]:
        """The function-calling descriptor to show a model."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def signature(self) -> str:  # pragma: no cover - display only
        props = (self.parameters.get("properties") or {}).keys()
        return f"{self.name}({', '.join(props)})"


def tool(
    name: str | None = None,
    *,
    description: str = "",
    parameters: dict[str, Any] | None = None,
    scopes: set[str] | frozenset[str] = frozenset(),
    timeout_s: float = 10.0,
    retries: int = 0,
    side_effects: bool = False,
) -> Callable[[Handler], Tool]:
    """Decorator turning a function into a :class:`Tool`.

    With no ``parameters``, a schema is inferred from the signature and type
    hints -- enough for simple tools, and a reason not to hand-maintain a
    schema that can drift from the code it describes.
    """

    def decorate(func: Handler) -> Tool:
        return Tool(
            name=name or func.__name__,
            description=description or (inspect.getdoc(func) or "").strip().split("\n")[0],
            parameters=parameters or infer_schema(func),
            handler=func,
            scopes=frozenset(scopes),
            timeout_s=timeout_s,
            retries=retries,
            side_effects=side_effects,
        )

    return decorate


_HINT_TO_JSON: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

#: The same mapping by name, for annotations that arrive as strings.
_NAME_TO_JSON = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "list": "array",
    "dict": "object",
    "Any": "string",
}


def _json_type_of(annotation: Any) -> str:
    """Map a Python annotation to a JSON Schema type name.

    Three shapes have to be handled, and missing any of them made every
    inferred parameter a ``string`` -- so passing an int where the signature
    said ``int`` was rejected by the validator:

    * the type itself (``int``);
    * the **string** form, which is what a module using
      ``from __future__ import annotations`` always produces;
    * a union, resolved or unresolved (``float | None``), where the JSON type
      comes from the first non-``None`` member.
    """
    if annotation is inspect.Parameter.empty or annotation is None:
        return "string"

    direct = _HINT_TO_JSON.get(annotation)
    if direct is not None:
        return direct

    # A resolved union (int | None, Optional[int], Union[int, str]).
    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        members = [a for a in get_args(annotation) if a is not type(None)]
        return _json_type_of(members[0]) if members else "string"

    # A resolved generic (list[str], dict[str, int]).
    if origin is not None:
        return _HINT_TO_JSON.get(origin, "object" if origin is dict else "array")

    text = annotation if isinstance(annotation, str) else getattr(annotation, "__name__", "")
    text = str(text).strip()
    if "|" in text:  # unresolved string union
        members = [m.strip() for m in text.split("|") if m.strip() not in ("None", "NoneType")]
        text = members[0] if members else ""
    if text.startswith(("Optional[", "optional[")):
        text = text[text.index("[") + 1 : -1].strip()
    for prefix, json_type in (
        ("list[", "array"), ("List[", "array"), ("tuple[", "array"), ("Tuple[", "array"),
        ("dict[", "object"), ("Dict[", "object"),
    ):
        if text.startswith(prefix):
            return json_type
    return _NAME_TO_JSON.get(text, "string")


def infer_schema(func: Handler) -> dict[str, Any]:
    """Build a JSON Schema from a function signature and its type hints."""
    signature = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:  # pragma: no cover - unresolvable forward references
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for parameter in signature.parameters.values():
        if parameter.name in ("self", "cls") or parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        annotation = hints.get(parameter.name, parameter.annotation)
        entry: dict[str, Any] = {"type": _json_type_of(annotation)}
        if parameter.default is inspect.Parameter.empty:
            required.append(parameter.name)
        else:
            entry["default"] = parameter.default
        properties[parameter.name] = entry

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


class ToolRegistry:
    """Holds tools and runs them under validation, scopes and a timeout."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for item in tools or []:
            self.register(item)

    # ----------------------------------------------------------- management

    def register(self, item: Tool) -> Tool:
        if item.name in self._tools:
            raise ToolError(
                f"a tool named {item.name!r} is already registered",
                tool=item.name,
                retryable=False,
            )
        self._tools[item.name] = item
        return item

    def add(self, *tools: Tool) -> ToolRegistry:
        for item in tools:
            self.register(item)
        return self

    def get(self, name: str) -> Tool:
        found = self._tools.get(name)
        if found is None:
            raise ToolNotFound(name, list(self._tools))
        return found

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def visible_to(self, scopes: set[str] | frozenset[str]) -> list[Tool]:
        """Tools a caller with these scopes may actually use.

        A model should not be shown tools it will be refused: offering them
        only teaches it to try, and every attempt costs a round trip.
        """
        granted = frozenset(scopes)
        return [t for t in self._tools.values() if t.scopes <= granted]

    def describe(self, scopes: set[str] | frozenset[str] | None = None) -> list[dict[str, Any]]:
        tools = self._tools.values() if scopes is None else self.visible_to(scopes)
        return [t.describe() for t in sorted(tools, key=lambda t: t.name)]

    def catalog(self, scopes: set[str] | frozenset[str] | None = None) -> str:
        """A compact text listing, for prompts that are not using function calls."""
        tools = self._tools.values() if scopes is None else self.visible_to(scopes)
        lines = []
        for item in sorted(tools, key=lambda t: t.name):
            props = (item.parameters.get("properties") or {})
            required = set(item.parameters.get("required") or [])
            args = ", ".join(
                f"{k}{'' if k in required else '?'}: {v.get('type', 'any')}"
                for k, v in props.items()
            )
            lines.append(f"- {item.name}({args}) — {item.description}")
        return "\n".join(lines)

    # ------------------------------------------------------------- invoking

    async def call(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        scopes: set[str] | frozenset[str] = frozenset(),
        raise_on_error: bool = False,
    ) -> ToolResult:
        """Run a tool. Returns a :class:`ToolResult` rather than raising.

        A failed tool call is ordinary in an agent loop -- the agent is usually
        expected to read the error and try something else -- so the default is
        to report rather than unwind. Pass ``raise_on_error=True`` when the
        caller is a node that should fail.
        """
        started = time.perf_counter()
        try:
            found = self.get(name)
            self._authorise(found, scopes)
            prepared = self._prepare(found, arguments or {})
            value = await self._execute(found, prepared)
        except ToolError as exc:
            if raise_on_error:
                raise
            return ToolResult(
                name=name,
                ok=False,
                error=exc.message,
                duration_ms=(time.perf_counter() - started) * 1000,
            )
        return ToolResult(
            name=name,
            ok=True,
            value=value,
            duration_ms=(time.perf_counter() - started) * 1000,
        )

    @staticmethod
    def _authorise(item: Tool, scopes: set[str] | frozenset[str]) -> None:
        granted = frozenset(scopes)
        if not item.scopes <= granted:
            raise ToolPermissionError(item.name, set(item.scopes), set(granted))

    @staticmethod
    def _prepare(item: Tool, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise ToolValidationError(item.name, ["arguments must be an object"])
        filled = apply_defaults(arguments, item.parameters)
        problems = validate(filled, item.parameters)
        if problems:
            raise ToolValidationError(item.name, problems)
        return filled

    async def _execute(self, item: Tool, arguments: dict[str, Any]) -> Any:
        attempts = 1 if item.side_effects else item.retries + 1
        last: ToolError | None = None

        for attempt in range(1, attempts + 1):
            try:
                return await self._run_once(item, arguments)
            except ToolTimeout as exc:
                # A timed-out side-effecting tool may have succeeded upstream.
                # Retrying it is worse than reporting the timeout.
                if item.side_effects or attempt == attempts:
                    raise
                last = exc
            except ToolError as exc:
                if not exc.retryable or attempt == attempts:
                    raise
                last = exc
            except Exception as exc:
                raise ToolError(
                    f"{item.name} raised {type(exc).__name__}: {exc}",
                    tool=item.name,
                    retryable=False,
                ) from exc
        raise last or ToolError(f"{item.name} failed", tool=item.name)  # pragma: no cover

    @staticmethod
    async def _run_once(item: Tool, arguments: dict[str, Any]) -> Any:
        async def invoke() -> Any:
            result = item.handler(**arguments)
            if inspect.isawaitable(result):
                return await result
            return result

        if item.timeout_s and item.timeout_s > 0:
            try:
                return await asyncio.wait_for(invoke(), timeout=item.timeout_s)
            except TimeoutError as exc:
                raise ToolTimeout(item.name, item.timeout_s) from exc
        return await invoke()


__all__ = ["Handler", "Tool", "ToolRegistry", "ToolResult", "infer_schema", "tool"]
