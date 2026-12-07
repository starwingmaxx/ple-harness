"""Async client for OpenAI-compatible chat completions."""

import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class ModelConfig:
    """API routing, reporting identity, and retry settings."""

    base_url: str
    api_key: str
    api_model: str
    report_model: str | None
    request_timeout_sec: float = 1800
    max_retries: int = 4

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ModelConfig":
        """Read the model settings from the supplied environment."""
        values = os.environ if env is None else env
        report_model = values.get("MODEL_API") or None
        return cls(
            base_url=values.get("MODEL_BASE_URL") or values.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1",
            api_key=values.get("MODEL_API_KEY") or values.get("OPENAI_API_KEY", ""),
            api_model=values.get("MODEL_API_MODEL")
            or (report_model or "gemini-4-neon").removeprefix("google-cloud/"),
            report_model=report_model,
        )


@dataclass
class Usage:
    """Token counts reported by the model API."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0

    @classmethod
    def from_payload(cls, data: dict[str, Any]) -> "Usage":
        """Accept both supported token-count conventions."""
        details = data.get("prompt_tokens_details") or {}
        return cls(
            int(data.get("prompt_tokens", data.get("input_tokens")) or 0),
            int(data.get("completion_tokens", data.get("output_tokens")) or 0),
            int(data.get("cache_read_tokens", details.get("cached_tokens")) or 0),
        )


@dataclass
class ToolCall:
    """A reassembled model tool invocation."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelResponse:
    """Text, tool calls, and usage for one completion."""

    content: str
    tool_calls: list[ToolCall]
    usage: Usage


class ModelError(Exception):
    """An API or transport failure after any applicable retries."""

    def __init__(self, status_code: int | None, body: str) -> None:
        self.status_code = status_code
        self.body = body[:2000]
        super().__init__(f"Model request failed ({status_code}): {self.body}")


@dataclass
class _Completion:
    content: list[str] = field(default_factory=list)
    calls: dict[int, list[str]] = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)

    def add(self, payload: dict[str, Any]) -> None:
        if payload.get("usage") is not None:
            self.usage = Usage.from_payload(payload["usage"])
        choices = payload.get("choices") or []
        if not choices:
            return
        choice = choices[0]
        message = choice.get("delta") or choice.get("message") or {}
        if message.get("content"):
            self.content.append(message["content"])
        for position, call in enumerate(message.get("tool_calls") or []):
            parts = self.calls.setdefault(call.get("index", position), ["", "", ""])
            function = call.get("function") or {}
            parts[0] += call.get("id") or ""
            parts[1] += function.get("name") or ""
            parts[2] += function.get("arguments") or ""

    def response(self) -> ModelResponse:
        calls = []
        for index in sorted(self.calls):
            call_id, name, raw = self.calls[index]
            try:
                arguments = json.loads(raw)
            except ValueError:
                arguments = None
            if not isinstance(arguments, dict):
                arguments = {"_raw": raw}
            calls.append(ToolCall(call_id, name, arguments))
        return ModelResponse("".join(self.content), calls, self.usage)


class ModelClient:
    """Execute completions with bounded retries and per-call HTTP cleanup."""

    def __init__(
        self,
        config: ModelConfig,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.config = config
        self.sleep = sleep

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        """Read a streamed or plain JSON completion."""
        config = self.config
        headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
        payload = {"model": config.api_model, "messages": messages, "stream": True}
        if tools is not None:
            payload["tools"] = tools
        url = f"{config.base_url.rstrip('/')}/chat/completions"
        async with httpx.AsyncClient(timeout=config.request_timeout_sec, trust_env=False) as client:
            for attempt in range(max(0, config.max_retries) + 1):
                try:
                    async with client.stream("POST", url, json=payload, headers=headers) as response:
                        if not response.is_success:
                            await response.aread()
                            raise ModelError(response.status_code, response.text)
                        completion = _Completion()
                        if "text/event-stream" in response.headers.get("content-type", "").lower():
                            async for line in response.aiter_lines():
                                if line.startswith("data:"):
                                    data = line[5:].strip()
                                    if data and data != "[DONE]":
                                        completion.add(json.loads(data))
                        else:
                            await response.aread()
                            completion.add(response.json())
                        return completion.response()
                except ModelError as exc:
                    if exc.status_code not in {429, 500, 502, 503, 504}:
                        raise
                    error = exc
                except (httpx.TimeoutException, httpx.ConnectError) as exc:
                    error = ModelError(None, str(exc))
                if attempt >= config.max_retries:
                    raise error
                await self.sleep(min(30, 2**attempt))
        raise AssertionError("Retry loop must return or raise")
