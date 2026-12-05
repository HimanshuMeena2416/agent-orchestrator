"""Model providers.

``ScriptedModel`` is the offline default and the reason the tests and the demo
run with no API key. It is a rule-based responder: patterns are matched against
the prompt and the matching reply is returned, deterministically.

That matters for more than convenience. The behaviours worth testing in an
orchestrator -- a critic that rejects twice then approves, a planner that emits
malformed JSON, a worker that loops -- are all *sequences*. Against a real model
they are unreproducible; scripted, they are ordinary test cases.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from orchestrator.types import Usage


@dataclass(slots=True)
class ModelReply:
    text: str
    model: str = ""
    usage: Usage = field(default_factory=Usage)

    def json(self, *, default: Any = None) -> Any:
        """Parse the reply as JSON, tolerating what models actually emit.

        Fenced blocks and surrounding prose are routine. Returning ``default``
        rather than raising lets a node decide whether a malformed reply is a
        retry, a fallback, or a failure -- which is a policy decision, not a
        parsing one.
        """
        return parse_json(self.text, default=default)


@runtime_checkable
class Model(Protocol):
    name: str

    async def complete(
        self, system: str, user: str, *, max_tokens: int = 1024
    ) -> ModelReply: ...


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json(text: str, *, default: Any = None) -> Any:
    """Best-effort JSON extraction from model output."""
    if not text:
        return default

    candidates: list[str] = []
    fenced = _FENCE.search(text)
    if fenced:
        candidates.append(fenced.group(1).strip())
    candidates.append(text.strip())

    # Last resort: the outermost {...} or [...] in the text.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (ValueError, TypeError):
            continue
    return default


@dataclass(slots=True)
class Rule:
    """A prompt pattern and the reply it produces."""

    pattern: str
    reply: str
    #: Match only the Nth time this rule's pattern is seen (1-based). This is
    #: how "reject, reject, approve" is expressed.
    on_call: int | None = None
    regex: bool = False

    def matches(self, prompt: str, seen: int) -> bool:
        if self.on_call is not None and seen != self.on_call:
            return False
        if self.regex:
            return re.search(self.pattern, prompt, re.IGNORECASE | re.DOTALL) is not None
        return self.pattern.lower() in prompt.lower()


class ScriptedModel:
    """Deterministic, offline, rule-based model."""

    def __init__(
        self,
        rules: list[Rule] | None = None,
        *,
        fallback: str = "",
        name: str = "scripted",
        cost_per_call_usd: float = 0.0,
    ) -> None:
        self.rules = list(rules or [])
        self.fallback = fallback
        self.name = name
        self.cost_per_call_usd = cost_per_call_usd
        self.calls: list[tuple[str, str]] = []
        self._pattern_counts: dict[str, int] = {}

    def add(self, pattern: str, reply: str, **kwargs: Any) -> ScriptedModel:
        self.rules.append(Rule(pattern=pattern, reply=reply, **kwargs))
        return self

    async def complete(
        self, system: str, user: str, *, max_tokens: int = 1024
    ) -> ModelReply:
        prompt = f"{system}\n{user}"
        self.calls.append((system, user))

        # Count per pattern, so on_call is per rule rather than global.
        for rule in self.rules:
            if rule.matches(prompt, self._pattern_counts.get(rule.pattern, 0) + 1):
                self._pattern_counts[rule.pattern] = (
                    self._pattern_counts.get(rule.pattern, 0) + 1
                )
                return self._reply(rule.reply, prompt)

        for rule in self.rules:
            # Bump the counter even on a miss, or an on_call rule can never be
            # reached after a different rule matched first.
            if rule.on_call is not None and rule.matches(prompt, rule.on_call):
                continue

        return self._reply(self.fallback, prompt)

    def _reply(self, text: str, prompt: str) -> ModelReply:
        return ModelReply(
            text=text,
            model=self.name,
            usage=Usage(
                prompt_tokens=max(1, len(prompt) // 4),
                completion_tokens=max(1, len(text) // 4),
                cost_usd=self.cost_per_call_usd,
                model_calls=1,
            ),
        )

    @property
    def call_count(self) -> int:
        return len(self.calls)


class SequenceModel:
    """Returns replies in order, ignoring the prompt. The simplest stub."""

    def __init__(self, replies: list[str], *, name: str = "sequence") -> None:
        self.replies = list(replies)
        self.name = name
        self.calls: list[tuple[str, str]] = []

    async def complete(
        self, system: str, user: str, *, max_tokens: int = 1024
    ) -> ModelReply:
        index = len(self.calls)
        self.calls.append((system, user))
        text = self.replies[index] if index < len(self.replies) else ""
        return ModelReply(
            text=text,
            model=self.name,
            usage=Usage(
                prompt_tokens=max(1, len(system + user) // 4),
                completion_tokens=max(1, len(text) // 4),
                model_calls=1,
            ),
        )


class OpenAIModel:
    """Real completions via an OpenAI-compatible endpoint.

    ``base_url`` makes this work against Groq, Together, vLLM, Ollama, or the
    ``llm-gateway`` sibling project.
    """

    #: USD per 1M tokens.
    PRICING = {
        "gpt-4o-mini": (0.15, 0.60),
        "gpt-4o": (2.50, 10.00),
    }

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model
        self.name = f"openai:{model}"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "OpenAIModel needs an API key: pass api_key= or set OPENAI_API_KEY"
            )
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_s = timeout_s

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        prompt_rate, completion_rate = self.PRICING.get(self.model, (0.0, 0.0))
        return (prompt_tokens * prompt_rate + completion_tokens * completion_rate) / 1_000_000

    async def complete(
        self, system: str, user: str, *, max_tokens: int = 1024
    ) -> ModelReply:
        import httpx

        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "max_tokens": max_tokens,
                    "temperature": self.temperature,
                },
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            response.raise_for_status()
            body = response.json()

        raw_usage = body.get("usage") or {}
        prompt_tokens = int(raw_usage.get("prompt_tokens", 0))
        completion_tokens = int(raw_usage.get("completion_tokens", 0))
        return ModelReply(
            text=body["choices"][0]["message"]["content"] or "",
            model=body.get("model", self.model),
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=self._cost(prompt_tokens, completion_tokens),
                model_calls=1,
            ),
        )


__all__ = [
    "Model",
    "ModelReply",
    "OpenAIModel",
    "Rule",
    "ScriptedModel",
    "SequenceModel",
    "parse_json",
]
