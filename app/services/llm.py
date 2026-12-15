"""LLM providers.

The agent talks to an `LLM` interface, so the tool-calling loop can be tested
deterministically with `StubLLM` and run for real with `OpenAILLM`. Both
support plain chat, tool calling and a JSON-schema structured response.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import httpx

from ..config import get_settings


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


class LLM(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse: ...


class StubLLM:
    """Deterministic stand-in.

    Pass a list of responses to replay, or a callable that builds the response
    from the conversation. Used by the test suite and by LLM_PROVIDER=stub.
    """

    def __init__(self, script: list[LLMResponse] | None = None, responder: Callable[[list[dict[str, Any]]], LLMResponse] | None = None):
        self.script = list(script or [])
        self.responder = responder
        self.calls: list[list[dict[str, Any]]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls.append(messages)
        if response_schema is not None and not self.script:
            # Structured extraction with no script: say "nothing new".
            return LLMResponse(content=json.dumps({"preferences": []}))
        if self.responder is not None:
            return self.responder(messages)
        if self.script:
            return self.script.pop(0)
        return LLMResponse(content="I could not find anything else to add.")


class OpenAILLM:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", base_url: str = "https://api.openai.com/v1"):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for LLM_PROVIDER=openai")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0.2}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "structured_output", "schema": response_schema, "strict": True},
            }
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=60.0,
        )
        response.raise_for_status()
        data = response.json()
        message = data["choices"][0]["message"]
        tool_calls = [
            ToolCall(
                id=call["id"],
                name=call["function"]["name"],
                arguments=json.loads(call["function"].get("arguments") or "{}"),
            )
            for call in message.get("tool_calls") or []
        ]
        return LLMResponse(content=message.get("content"), tool_calls=tool_calls, raw=data)


def get_llm() -> LLM:
    settings = get_settings()
    provider = settings.llm_provider.lower()
    if provider == "openai":
        return OpenAILLM(settings.openai_api_key, model=settings.llm_model, base_url=settings.openai_base_url)
    if provider == "stub":
        return StubLLM()
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")
