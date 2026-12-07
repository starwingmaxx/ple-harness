"""Exercise streaming and retry behavior against a local model stub."""

import asyncio
import json
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

import pytest

from model_client import ModelClient, ModelConfig, ModelError, ToolCall, Usage


@contextmanager
def model_server(
    replies: list[tuple[int, str, str]],
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Serve scripted responses and capture payloads in request order."""
    requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            index = len(requests)
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, content_type, body = replies[min(index, len(replies) - 1)]
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


def _stream_reply() -> tuple[int, str, str]:
    chunks = [
        {"choices": [{"delta": {"content": "Hello ", "tool_calls": [
            {"index": 0, "id": "call_", "function": {"name": "ex", "arguments": '{"comm'}}
        ]}}]},
        {"choices": [{"delta": {"content": "PLE", "tool_calls": [
            {"index": 0, "id": "1", "function": {"name": "ec", "arguments": 'and":"pwd"}'}}
        ]}}]},
        {"choices": [], "usage": {
            "prompt_tokens": 12, "completion_tokens": 7,
            "prompt_tokens_details": {"cached_tokens": 3},
        }},
    ]
    stream = ": keep-alive\n\n" + "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return 200, "text/event-stream", stream + "data: [DONE]\n\n"


def test_sse_completion() -> None:
    with model_server([_stream_reply()]) as (url, requests):
        config = ModelConfig(url, "", "api-model", "report-model")
        response = asyncio.run(ModelClient(config).complete([{"role": "user", "content": "Hello"}]))
    assert response.content == "Hello PLE"
    assert response.tool_calls == [ToolCall("call_1", "exec", {"command": "pwd"})]
    assert response.usage == Usage(12, 7, 3)
    assert requests[0]["model"] == "api-model"
    assert requests[0]["stream"] is True


def test_retry_429() -> None:
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    with model_server([(429, "text/plain", "retry"), _stream_reply()]) as (url, requests):
        config = ModelConfig(url, "", "api-model", None)
        response = asyncio.run(ModelClient(config, sleep=sleep).complete([]))
    assert response.content == "Hello PLE"
    assert len(requests) == 2
    assert delays == [1]


def test_400_is_not_retried() -> None:
    with model_server([(400, "text/plain", "bad request"), _stream_reply()]) as (url, requests):
        config = ModelConfig(url, "", "api-model", None)
        with pytest.raises(ModelError) as caught:
            asyncio.run(ModelClient(config).complete([]))
    assert caught.value.status_code == 400
    assert caught.value.body == "bad request"
    assert len(requests) == 1
