"""Run the real WebSocket handler against a fake evaluator and model."""

import asyncio
import base64
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import websockets

import serve
from harness import MAX_FRAME
from test_model_client import model_server


def _task(workdir: Path) -> dict[str, Any]:
    return {
        "type": "task",
        "protocol": 1,
        "session": "abc",
        "instruction": "Write hello ple to out/note.txt.",
        "workdir": str(workdir),
        "limits": {
            "agent_timeout_sec": None, "exec_timeout_sec": 600,
            "max_output_bytes": 100000, "max_write_bytes": 10000000,
        },
        "mcp_servers": [],
    }


def _reply(
    name: str | None = None, **arguments: str,
) -> tuple[int, str, str]:
    message: dict[str, Any] = {"content": "Working on the task."}
    if name:
        message["tool_calls"] = [{
            "id": f"call_{name}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]
    return 200, "application/json", json.dumps({
        "choices": [{"message": message}],
        "usage": {"input_tokens": 5, "output_tokens": 3, "cache_read_tokens": 1},
    })


def _evaluate(frame: dict[str, Any], workdir: Path) -> dict[str, Any]:
    result = {"type": "result", "id": frame["id"]}
    match frame["type"]:
        case "exec":
            process = subprocess.run(
                ["bash", "-c", frame["command"]], cwd=workdir, check=False,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5,
            )
            return dict(result, exit_code=process.returncode, output=process.stdout.decode(),
                        truncated=False, timed_out=False)
        case "read_file":
            data = (workdir / frame["path"]).read_bytes()
            return dict(result, ok=True, content_b64=base64.b64encode(data).decode(),
                        size=len(data), truncated=False)
        case "write_file":
            path = workdir / frame["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            data = base64.b64decode(frame["content_b64"])
            with path.open("ab" if frame["append"] else "wb") as file:
                file.write(data)
            return dict(result, ok=True, size=len(data))
    raise AssertionError(f"Unexpected evaluator request: {frame}")


def _configure(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("MODEL_BASE_URL", url)
    monkeypatch.setenv("MODEL_API", "google-cloud/stub")
    monkeypatch.setenv("MODEL_API_MODEL", "stub")
    monkeypatch.setenv("HARNESS_BUDGET_SEC", "1200")
    monkeypatch.setenv("HARNESS_MAX_TURNS", "80")
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_protocol_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = "Delivered out/note.txt."
    replies = [
        _reply("exec", command="mkdir -p out && printf 'hello ple' > out/note.txt"),
        _reply("read_file", path="out/note.txt"),
        _reply("finish_task", final_message=expected),
    ]

    async def exchange() -> None:
        async with websockets.serve(serve.handle, "127.0.0.1", 0, max_size=MAX_FRAME,
                                    ping_interval=None) as server:
            port = server.sockets[0].getsockname()[1]
            async with asyncio.timeout(5), websockets.connect(
                f"ws://127.0.0.1:{port}", proxy=None,
            ) as ws:
                await ws.send(json.dumps(_task(tmp_path)))
                ids: set[str] = set()
                usage_frames = []
                async for raw in ws:
                    frame = json.loads(raw)
                    match frame["type"]:
                        case "done":
                            assert frame["final_message"] == expected
                            break
                        case "usage":
                            usage_frames.append(frame)
                        case "log":
                            pass
                        case _:
                            request_id = frame["id"]
                            assert isinstance(request_id, str) and 0 < len(request_id) <= 128
                            assert request_id not in ids
                            ids.add(request_id)
                            result = await asyncio.to_thread(_evaluate, frame, tmp_path)
                            await ws.send(json.dumps(result))
                else:
                    pytest.fail("Connection closed before done")
                assert len(usage_frames) == 3
                assert all(frame == {
                    "type": "usage", "model": "google-cloud/stub", "input_tokens": 5,
                    "output_tokens": 3, "cache_read_tokens": 1,
                } for frame in usage_frames)

    with model_server(replies) as (url, requests):
        _configure(monkeypatch, url)
        asyncio.run(exchange())
    assert (tmp_path / "out/note.txt").read_text(encoding="utf-8") == "hello ple"
    assert "Inventory:" in requests[0]["messages"][1]["content"]
    assert any('"content": "hello ple"' in message["content"]
               for message in requests[2]["messages"] if message["role"] == "tool")


def test_cancel_pending_inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def exchange() -> None:
        async with websockets.serve(serve.handle, "127.0.0.1", 0, max_size=MAX_FRAME,
                                    ping_interval=None) as server:
            port = server.sockets[0].getsockname()[1]
            async with asyncio.timeout(3), websockets.connect(
                f"ws://127.0.0.1:{port}", proxy=None,
            ) as ws:
                await ws.send(json.dumps(_task(tmp_path)))
                assert json.loads(await ws.recv())["type"] == "exec"
                await ws.send(json.dumps({"type": "cancel", "reason": "timeout"}))
                frame = json.loads(await ws.recv())
                assert frame["type"] == "done"
                assert "timeout" in frame["final_message"]

    with model_server([_reply()]) as (url, requests):
        _configure(monkeypatch, url)
        asyncio.run(exchange())
    assert requests == []
