from __future__ import annotations

import asyncio

import pytest

from orchestrator.errors import (
    ToolError,
    ToolNotFound,
    ToolPermissionError,
    ToolValidationError,
)
from orchestrator.schema import apply_defaults, validate
from orchestrator.tools import Tool, ToolRegistry, infer_schema, tool

# asyncio_mode = "auto" picks up async tests; no module-level mark needed
# (one would also be applied to the sync tests here, which warns).

SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 2, "maxLength": 50},
        "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 3},
        "mode": {"type": "string", "enum": ["fast", "thorough"]},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
    "required": ["query"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- validator


def test_a_valid_object_produces_no_problems():
    assert validate({"query": "hello", "limit": 5, "mode": "fast"}, SCHEMA) == []


def test_a_missing_required_property_is_reported():
    problems = validate({"limit": 2}, SCHEMA)
    assert any("missing required property 'query'" in p for p in problems)


def test_a_wrong_type_names_both_the_expected_and_actual_type():
    """The message is written to be handed back to a model."""
    problems = validate({"query": 42}, SCHEMA)
    assert problems == ["query: expected string, got integer"]


def test_all_problems_are_reported_not_just_the_first():
    """An agent that sent three bad arguments should learn all three at once."""
    problems = validate({"query": "x", "limit": 99, "mode": "vibes"}, SCHEMA)
    assert len(problems) == 3


def test_unexpected_properties_are_rejected_and_the_known_ones_listed():
    problems = validate({"query": "hello", "colour": "red"}, SCHEMA)
    assert any("unexpected" in p and "accepted:" in p for p in problems)


def test_enum_violations_list_the_allowed_values():
    problems = validate({"query": "hello", "mode": "sideways"}, SCHEMA)
    assert "'fast'" in problems[0] and "'thorough'" in problems[0]


def test_numeric_bounds_are_enforced():
    assert validate({"query": "ok", "limit": 0}, SCHEMA)
    assert validate({"query": "ok", "limit": 11}, SCHEMA)
    assert validate({"query": "ok", "limit": 5}, SCHEMA) == []


def test_string_length_is_enforced():
    assert validate({"query": "a"}, SCHEMA)
    assert validate({"query": "a" * 51}, SCHEMA)


def test_array_items_are_validated_with_an_indexed_path():
    problems = validate({"query": "ok", "tags": ["a", 2]}, SCHEMA)
    assert problems == ["tags[1]: expected string, got integer"]


def test_array_length_is_enforced():
    assert validate({"query": "ok", "tags": ["a", "b", "c", "d"]}, SCHEMA)


def test_a_boolean_is_not_accepted_as_an_integer():
    """In Python True == 1; accepting it where a count was required hides bugs."""
    assert validate(True, {"type": "integer"}) == ["(root): expected integer, got boolean"]


def test_an_integer_is_accepted_as_a_number():
    assert validate(3, {"type": "number"}) == []


def test_nested_objects_report_a_dotted_path():
    schema = {
        "type": "object",
        "properties": {
            "user": {
                "type": "object",
                "properties": {"age": {"type": "integer", "minimum": 0}},
            }
        },
    }
    problems = validate({"user": {"age": -1}}, schema)
    assert problems == ["user.age: -1 is below minimum 0"]


def test_a_union_type_accepts_either():
    schema = {"type": ["string", "null"]}
    assert validate("x", schema) == []
    assert validate(None, schema) == []
    assert validate(3, schema)


def test_pattern_is_enforced():
    schema = {"type": "string", "pattern": r"^[A-Z]{3}$"}
    assert validate("ABC", schema) == []
    assert validate("abc", schema)


def test_unique_items_is_enforced():
    schema = {"type": "array", "uniqueItems": True}
    assert validate([1, 2], schema) == []
    assert validate([1, 1], schema)


def test_defaults_are_filled_for_absent_properties():
    assert apply_defaults({"query": "x"}, SCHEMA) == {"query": "x", "limit": 3}


def test_defaults_do_not_overwrite_what_was_sent():
    assert apply_defaults({"query": "x", "limit": 9}, SCHEMA)["limit"] == 9


# ------------------------------------------------------------- inference


def test_a_schema_is_inferred_from_the_signature():
    def search(query: str, limit: int = 5, deep: bool = False) -> str:
        return ""

    schema = infer_schema(search)
    assert schema["required"] == ["query"]
    assert schema["properties"]["limit"] == {"type": "integer", "default": 5}
    assert schema["properties"]["deep"]["type"] == "boolean"
    assert schema["additionalProperties"] is False


# ---------------------------------------------------------------- registry


@tool(description="Echo the query back.", scopes={"kb.read"})
async def echo(query: str, times: int = 1) -> str:
    return " ".join([query] * times)


@tool(description="Always explodes.", scopes=set())
async def boom(query: str) -> str:
    raise RuntimeError("kaboom")


@tool(description="Takes forever.", timeout_s=0.05)
async def slow(query: str) -> str:
    await asyncio.sleep(5)
    return "never"


def registry() -> ToolRegistry:
    return ToolRegistry([echo, boom, slow])


async def test_a_valid_call_succeeds():
    result = await registry().call(
        "echo", {"query": "hi", "times": 2}, scopes={"kb.read"}
    )
    assert result.ok
    assert result.value == "hi hi"


async def test_defaults_are_applied_before_the_handler_runs():
    result = await registry().call("echo", {"query": "hi"}, scopes={"kb.read"})
    assert result.value == "hi"


async def test_invalid_arguments_are_reported_without_calling_the_handler():
    result = await registry().call("echo", {"times": 2}, scopes={"kb.read"})
    assert not result.ok
    assert "missing required property" in result.error


async def test_a_missing_scope_is_refused_and_names_what_is_needed():
    result = await registry().call("echo", {"query": "hi"}, scopes=set())
    assert not result.ok
    assert "kb.read" in result.error


async def test_an_unknown_tool_lists_the_registered_ones():
    result = await registry().call("nope", {}, scopes=set())
    assert not result.ok
    assert "echo" in result.error


async def test_a_handler_exception_becomes_a_tool_error_not_a_crash():
    result = await registry().call("boom", {"query": "x"})
    assert not result.ok
    assert "kaboom" in result.error


async def test_a_timeout_is_enforced():
    result = await registry().call("slow", {"query": "x"})
    assert not result.ok
    assert "timeout" in result.error


async def test_raise_on_error_unwinds_for_callers_that_should_fail():
    with pytest.raises(ToolValidationError):
        await registry().call("echo", {}, scopes={"kb.read"}, raise_on_error=True)
    with pytest.raises(ToolPermissionError):
        await registry().call("echo", {"query": "x"}, raise_on_error=True)
    with pytest.raises(ToolNotFound):
        await registry().call("nope", {}, raise_on_error=True)


async def test_retries_are_attempted_for_a_retryable_failure():
    attempts = {"n": 0}

    async def flaky(query: str) -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ToolError("transient", tool="flaky", retryable=True)
        return "ok"

    item = Tool(
        name="flaky",
        description="",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
        handler=flaky,
        retries=2,
    )
    result = await ToolRegistry([item]).call("flaky", {"query": "x"})
    assert result.ok
    assert attempts["n"] == 3


async def test_a_side_effecting_tool_is_never_retried_on_timeout():
    """A payment that timed out may have succeeded; retrying is worse."""
    calls = {"n": 0}

    async def charge(amount: int) -> str:
        calls["n"] += 1
        await asyncio.sleep(5)
        return "charged"

    item = Tool(
        name="charge",
        description="",
        parameters={
            "type": "object",
            "properties": {"amount": {"type": "integer"}},
            "required": ["amount"],
        },
        handler=charge,
        timeout_s=0.05,
        retries=3,
        side_effects=True,
    )
    result = await ToolRegistry([item]).call("charge", {"amount": 10})
    assert not result.ok
    assert calls["n"] == 1


async def test_a_sync_handler_is_supported():
    def plain(query: str) -> str:
        return query.upper()

    item = Tool(
        name="plain",
        description="",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=plain,
    )
    result = await ToolRegistry([item]).call("plain", {"query": "hi"})
    assert result.value == "HI"


def test_registering_a_duplicate_name_is_refused():
    reg = registry()
    with pytest.raises(ToolError, match="already registered"):
        reg.register(echo)


def test_only_authorised_tools_are_shown_to_a_model():
    """Offering a tool that will be refused only teaches an agent to try."""
    reg = registry()
    visible = {t.name for t in reg.visible_to({"kb.read"})}
    assert "echo" in visible
    assert {t.name for t in reg.visible_to(set())} == {"boom", "slow"}


def test_the_descriptor_matches_the_validating_schema():
    """Two sources of truth is how an agent ends up calling a dead parameter."""
    described = registry().describe()
    entry = next(d for d in described if d["function"]["name"] == "echo")
    assert entry["function"]["parameters"] is echo.parameters


def test_the_catalog_marks_optional_arguments():
    catalog = registry().catalog({"kb.read"})
    assert "echo(query: string, times?: integer)" in catalog


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        ("str", "string"),
        ("int", "integer"),
        ("float", "number"),
        ("bool", "boolean"),
        ("list[str]", "array"),
        ("dict[str, int]", "object"),
        ("int | None", "integer"),
        ("Optional[float]", "number"),
    ],
)
def test_annotations_resolve_whether_or_not_they_are_strings(annotation, expected):
    """Regression: with `from __future__ import annotations` every annotation
    arrives as a string, and treating them all as "string" made the validator
    reject an int passed to a parameter declared int."""
    from orchestrator.tools import _json_type_of

    assert _json_type_of(annotation) == expected
