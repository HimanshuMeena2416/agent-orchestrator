"""A small JSON Schema validator.

Enough of the spec to describe tool arguments, and nothing more: ``type``,
``properties``, ``required``, ``enum``, ``items``, numeric bounds, string
length and pattern, ``additionalProperties``.

Hand-rolled rather than depending on ``jsonschema`` for two reasons. The
dependency is large for the fraction used, and -- more importantly -- the error
messages here are written to be handed *back to a model*. "expected integer,
got string" plus the path is something an agent can act on; a spec-compliant
validator's output usually is not.
"""

from __future__ import annotations

import re
from typing import Any

#: JSON Schema type names mapped to Python types. ``bool`` is deliberately
#: excluded from "integer" and "number": in Python ``True == 1``, and silently
#: accepting a boolean where a count was required hides real bugs.
_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list, tuple),
    "object": (dict,),
    "null": (type(None),),
}


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _matches_type(value: Any, expected: str) -> bool:
    allowed = _TYPES.get(expected)
    if allowed is None:
        return True  # unknown type keyword: nothing to enforce
    if expected in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, allowed)


def validate(value: Any, schema: dict[str, Any], *, path: str = "") -> list[str]:
    """Validate ``value``. Returns a list of human-readable problems.

    Returning a list rather than raising on the first error is deliberate: an
    agent that sent three bad arguments should learn about all three in one
    round trip, not one per attempt.
    """
    problems: list[str] = []
    where = path or "(root)"

    expected = schema.get("type")
    if expected:
        expected_list = expected if isinstance(expected, list) else [expected]
        if not any(_matches_type(value, t) for t in expected_list):
            problems.append(
                f"{where}: expected {' or '.join(expected_list)}, got {_type_name(value)}"
            )
            # Further checks assume the type held; stop here for this node.
            return problems

    if "enum" in schema and value not in schema["enum"]:
        allowed = ", ".join(repr(v) for v in schema["enum"])
        problems.append(f"{where}: {value!r} is not one of [{allowed}]")

    if "const" in schema and value != schema["const"]:
        problems.append(f"{where}: must be {schema['const']!r}")

    if isinstance(value, str):
        problems += _check_string(value, schema, where)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        problems += _check_number(value, schema, where)
    elif isinstance(value, (list, tuple)):
        problems += _check_array(value, schema, where, path)
    elif isinstance(value, dict):
        problems += _check_object(value, schema, where, path)

    return problems


def _check_string(value: str, schema: dict[str, Any], where: str) -> list[str]:
    problems: list[str] = []
    if (limit := schema.get("minLength")) is not None and len(value) < limit:
        problems.append(f"{where}: shorter than minLength {limit} (got {len(value)})")
    if (limit := schema.get("maxLength")) is not None and len(value) > limit:
        problems.append(f"{where}: longer than maxLength {limit} (got {len(value)})")
    if (pattern := schema.get("pattern")) is not None:
        try:
            if re.search(pattern, value) is None:
                problems.append(f"{where}: does not match pattern {pattern!r}")
        except re.error:  # pragma: no cover - a broken schema, not broken data
            problems.append(f"{where}: schema has an invalid pattern {pattern!r}")
    return problems


def _check_number(value: float, schema: dict[str, Any], where: str) -> list[str]:
    problems: list[str] = []
    if (limit := schema.get("minimum")) is not None and value < limit:
        problems.append(f"{where}: {value} is below minimum {limit}")
    if (limit := schema.get("maximum")) is not None and value > limit:
        problems.append(f"{where}: {value} is above maximum {limit}")
    if (limit := schema.get("exclusiveMinimum")) is not None and value <= limit:
        problems.append(f"{where}: {value} must be greater than {limit}")
    if (limit := schema.get("exclusiveMaximum")) is not None and value >= limit:
        problems.append(f"{where}: {value} must be less than {limit}")
    if (step := schema.get("multipleOf")) and step > 0 and value % step != 0:
        problems.append(f"{where}: {value} is not a multiple of {step}")
    return problems


def _check_array(
    value: list | tuple, schema: dict[str, Any], where: str, path: str
) -> list[str]:
    problems: list[str] = []
    if (limit := schema.get("minItems")) is not None and len(value) < limit:
        problems.append(f"{where}: fewer than minItems {limit} (got {len(value)})")
    if (limit := schema.get("maxItems")) is not None and len(value) > limit:
        problems.append(f"{where}: more than maxItems {limit} (got {len(value)})")
    if schema.get("uniqueItems"):
        try:
            if len(set(map(_hashable, value))) != len(value):
                problems.append(f"{where}: items must be unique")
        except TypeError:  # pragma: no cover - unhashable nested structures
            pass
    item_schema = schema.get("items")
    if isinstance(item_schema, dict):
        for index, item in enumerate(value):
            problems += validate(item, item_schema, path=f"{path}[{index}]")
    return problems


def _check_object(
    value: dict, schema: dict[str, Any], where: str, path: str
) -> list[str]:
    problems: list[str] = []
    properties: dict[str, Any] = schema.get("properties") or {}

    for key in schema.get("required") or []:
        if key not in value:
            problems.append(f"{where}: missing required property {key!r}")

    if schema.get("additionalProperties") is False:
        unexpected = sorted(set(value) - set(properties))
        if unexpected:
            known = ", ".join(sorted(properties)) or "none"
            problems.append(
                f"{where}: unexpected propert{'y' if len(unexpected) == 1 else 'ies'} "
                f"{unexpected}; accepted: {known}"
            )

    for key, sub_schema in properties.items():
        if key in value and isinstance(sub_schema, dict):
            child = f"{path}.{key}" if path else key
            problems += validate(value[key], sub_schema, path=child)

    return problems


def _hashable(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _hashable(v)) for k, v in value.items()))
    return value


def apply_defaults(value: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Fill in ``default`` for absent properties.

    Models omit optional arguments constantly. Filling defaults here means a
    tool implementation never has to distinguish "not sent" from "sent as
    None".
    """
    properties: dict[str, Any] = schema.get("properties") or {}
    out = dict(value)
    for key, sub_schema in properties.items():
        if key not in out and isinstance(sub_schema, dict) and "default" in sub_schema:
            out[key] = sub_schema["default"]
    return out


__all__ = ["apply_defaults", "validate"]
