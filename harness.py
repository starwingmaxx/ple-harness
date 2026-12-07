"""Evaluator protocol and the Phase 1 engineering agent loop."""

import asyncio
import base64
import json
import math
import os
import shlex
import sys
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict
from typing import Any

from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed

from model_client import ModelClient, ToolCall, Usage

MAX_FRAME = 16 * 2**20
WRITE_CHUNK = 8_000_000
MODEL_RESULT_LIMIT = 120_000

SYSTEM_PROMPT = """You are an autonomous engineering agent working only through the
provided tools inside the task container. The instruction is your contract.
Identify the required deliverable paths first. Write a complete first version
of every deliverable early, then improve it. Verify that the files exist
before finishing. Never look for graders, tests, or an artifacts/ folder.
You have no web access. Finish by calling finish_task with a summary of the
deliverables and their paths."""

NUDGE = "Continue using the tools, or call finish_task when the deliverables are complete."


class TaskCancelled(Exception):
    """The evaluator cancelled this task or closed the connection."""


class TaskToolError(Exception):
    """The evaluator rejected a tool request or the request exceeded a limit."""


class TaskSession:
    """Multiplex requests and replies over one evaluator connection."""

    def __init__(self, ws: ServerConnection, limits: dict[str, Any] | None = None) -> None:
        self.ws = ws
        self.limits = limits or {}
        self.cancelled = asyncio.Event()
        self.cancel_reason = ""
        self._slots = asyncio.Semaphore(8)
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._next_id = 0

    def _cancel(self, reason: str) -> None:
        if self.cancelled.is_set():
            return
        self.cancel_reason = reason
        self.cancelled.set()
        for future in self._pending.values():
            if not future.done():
                future.set_exception(TaskCancelled(reason))

    async def receive(self) -> None:
        """Dispatch replies until cancelled or disconnected."""
        try:
            async for raw in self.ws:
                try:
                    frame = json.loads(raw)
                except (ValueError, UnicodeError):
                    frame = None
                if isinstance(frame, dict):
                    kind = frame.get("type")
                    if kind == "cancel":
                        self._cancel(str(frame.get("reason", "cancelled")))
                        return
                    if kind == "result":
                        request_id = frame.get("id")
                        future = self._pending.get(request_id) if isinstance(request_id, str) else None
                        if future is not None and not future.done():
                            future.set_result(frame)
                        continue
                print("Ignoring unrecognized evaluator frame", file=sys.stderr)
        except ConnectionClosed:
            pass
        finally:
            self._cancel("evaluator connection closed")

    async def call(self, request: dict[str, Any]) -> dict[str, Any]:
        """Send one request and wait for its matching result."""
        async with self._slots:
            if self.cancelled.is_set():
                raise TaskCancelled(self.cancel_reason)
            self._next_id += 1
            request_id = str(self._next_id)
            frame = json.dumps({**request, "id": request_id}, allow_nan=False)
            if len(frame) > MAX_FRAME:
                raise TaskToolError("Request exceeds the 16 MiB frame limit")
            future = asyncio.get_running_loop().create_future()
            self._pending[request_id] = future
            try:
                await self.ws.send(frame)
                return await future
            except ConnectionClosed as exc:
                raise TaskCancelled("evaluator connection closed") from exc
            finally:
                del self._pending[request_id]
                if future.done() and not future.cancelled():
                    future.exception()
                future.cancel()

    async def exec(self, command: str, timeout_sec: float | None = None) -> dict[str, Any]:
        """Execute a shell command with the evaluator's timeout as the default."""
        limit = self.limits.get("exec_timeout_sec") or 600
        timeout = limit if timeout_sec is None else min(timeout_sec, limit)
        if not math.isfinite(timeout) or timeout <= 0:
            raise TaskToolError("timeout_sec must be finite and positive")
        return await self.call({"type": "exec", "command": command, "timeout_sec": timeout})

    async def _read_result(self, path: str) -> dict[str, Any]:
        result = await self.call({"type": "read_file", "path": path})
        if not result.get("ok"):
            raise TaskToolError(result.get("error", "read_file failed"))
        return result

    async def read_file(self, path: str) -> bytes:
        """Read a file as bytes, raising when the evaluator reports failure."""
        result = await self._read_result(path)
        return base64.b64decode(result["content_b64"])

    async def write_file(self, path: str, data: bytes, append: bool = False) -> dict[str, Any]:
        """Split a write into ordered requests and stop at the first rejection."""
        chunk_size = min(WRITE_CHUNK, self.limits.get("max_write_bytes", WRITE_CHUNK))
        if chunk_size <= 0:
            raise TaskToolError("Evaluator write limit must be positive")
        for start in range(0, max(len(data), 1), chunk_size):
            chunk = data[start:start + chunk_size]
            result = await self.call({
                "type": "write_file",
                "path": path,
                "content_b64": base64.b64encode(chunk).decode("ascii"),
                "append": append or start > 0,
            })
            if not result.get("ok"):
                return result
        return result

    async def http(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        body: bytes = b"",
    ) -> dict[str, Any]:
        """Forward an HTTP request through the evaluator."""
        return await self.call({
            "type": "http",
            "method": method,
            "url": url,
            "headers": headers or {},
            "body_b64": base64.b64encode(body).decode("ascii"),
        })

    async def _notify(self, kind: str, **fields: Any) -> None:
        frame = json.dumps({"type": kind, **fields})
        if len(frame) > MAX_FRAME:
            name = next(iter(fields))
            fields[name] = fields[name][:MAX_FRAME // 12 - 100] + "…"
            frame = json.dumps({"type": kind, **fields})
        with suppress(ConnectionClosed):
            await self.ws.send(frame)

    async def log(self, text: str) -> None:
        """Send a log frame without occupying a request slot."""
        await self._notify("log", text=text)

    async def usage(self, model: str | None, usage: Usage) -> None:
        """Report token counts without occupying a request slot."""
        if model is not None:
            model = model[:MAX_FRAME // 12 - 100]
        await self._notify("usage", model=model, **asdict(usage))

    async def done(self, final_message: str) -> None:
        """Send the terminal success frame."""
        await self._notify("done", final_message=final_message)

    async def error(self, message: str) -> None:
        """Send the terminal error frame."""
        await self._notify("error", message=message)


def _tool(
    name: str, description: str, required: list[str], **types: str,
) -> dict[str, Any]:
    properties: dict[str, Any] = {key: {"type": value} for key, value in types.items()}
    if "headers" in properties:
        properties["headers"]["additionalProperties"] = {"type": "string"}
    return {"type": "function", "function": {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }}


TOOLS = [
    _tool("exec", "Run a shell command in the task container.", ["command"],
          command="string", timeout_sec="number"),
    _tool("read_file", "Read a file.", ["path"], path="string"),
    _tool("write_file", "Write UTF-8 text to a file.", ["path", "content"],
          path="string", content="string", append="boolean"),
    _tool("http", "Send an HTTP request via the task evaluator.", ["method", "url"],
          method="string", url="string", headers="object", body="string"),
    _tool("finish_task", "Finish with a summary and deliverable paths.", ["final_message"],
          final_message="string"),
]

_PARAMETERS = {tool["function"]["name"]: tool["function"]["parameters"] for tool in TOOLS}
_ARGUMENT_TYPES = {
    "string": (str,), "number": (int, float), "boolean": (bool,), "object": (dict,),
}


def _validate_arguments(call: ToolCall) -> None:
    parameters = _PARAMETERS.get(call.name)
    if parameters is None:
        raise TaskToolError(f"Unknown tool: {call.name}")
    properties = parameters["properties"]
    for required in parameters["required"]:
        if required not in call.arguments:
            raise TaskToolError(f"Missing required argument: {required}")
    for name, value in call.arguments.items():
        if name not in properties or type(value) not in _ARGUMENT_TYPES[properties[name]["type"]]:
            raise TaskToolError(f"Invalid argument: {name}")
    headers = call.arguments.get("headers", {})
    if any(not isinstance(value, str) for value in headers.values()):
        raise TaskToolError("HTTP header values must be strings")


def _model_result(result: dict[str, Any]) -> str:
    text = json.dumps(result, ensure_ascii=False)
    if len(text) <= MODEL_RESULT_LIMIT:
        return text
    # Encode the preview again so truncation always leaves valid JSON.
    preview = {"truncated_for_model": True, "preview": ""}
    allowance = MODEL_RESULT_LIMIT - len(json.dumps(preview, ensure_ascii=False))
    low, high = 0, min(len(text), allowance)
    while low < high:
        middle = (low + high + 1) // 2
        if len(json.dumps(text[:middle], ensure_ascii=False)) - 2 <= allowance:
            low = middle
        else:
            high = middle - 1
    preview["preview"] = text[:low]
    return json.dumps(preview, ensure_ascii=False)


async def _execute(session: TaskSession, call: ToolCall) -> tuple[dict[str, Any], str]:
    args = call.arguments
    if call.name == "exec":
        return await session.exec(**args), str(args["command"])
    if call.name == "read_file":
        path = args["path"]
        result = await session._read_result(path)
        data = base64.b64decode(result["content_b64"])
        try:
            result["content"] = data.decode("utf-8")
            del result["content_b64"]
        except UnicodeDecodeError:
            pass
        return result, path
    if call.name == "write_file":
        path = args["path"]
        result = await session.write_file(path, args["content"].encode("utf-8"),
                                          args.get("append", False))
        return result, path
    if call.name == "http":
        result = await session.http(args["method"], args["url"], args.get("headers"),
                                    args.get("body", "").encode("utf-8"))
        return result, f'{args["method"]} {args["url"]}'
    raise TaskToolError(f"Unknown tool: {call.name}")


def _task_message(task: dict[str, Any], inventory: str) -> str:
    message = (
        f'{task["instruction"]}\n\n'
        f'Workdir: {task["workdir"]}\nLimits: {json.dumps(task["limits"])}\n'
        f"Inventory:\n{inventory}"
    )
    if servers := task.get("mcp_servers"):
        names = ", ".join(str(server.get("name", server)) if isinstance(server, dict)
                          else str(server) for server in servers)
        message += (f"\nMCP servers: {names}. The MCP bridge is not enabled in this "
                    "skeleton (Phase 2). Work through files and shell tools.")
    return message


async def run_task(ws: ServerConnection, model_client_factory: Callable[[], ModelClient]) -> None:
    """Run one engineering task and send a terminal frame."""
    session = TaskSession(ws)
    try:
        task = json.loads(await ws.recv())
    except ConnectionClosed:
        return
    except (ValueError, UnicodeError):
        task = None
    if not isinstance(task, dict) or task.get("type") != "task":
        await session.error("Expected a task as the first frame")
        return

    last_text = ""
    actions: list[str] = []

    async def work() -> str:
        nonlocal last_text
        command = f'cd -- {shlex.quote(task["workdir"])} && pwd && find . -maxdepth 3 -type f | head -200'
        inventory = await session.exec(command)
        output = inventory.get("output", inventory.get("error", ""))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _task_message(task, output)},
        ]
        model = model_client_factory()
        for _ in range(int(os.environ.get("HARNESS_MAX_TURNS", "80"))):
            usage = Usage()
            try:
                response = await model.complete(messages, TOOLS)
                usage = response.usage
            finally:
                await session.usage(model.config.report_model, usage)
            if response.content:
                last_text = response.content
            assistant: dict[str, Any] = {"role": "assistant", "content": response.content}
            messages.append(assistant)
            if not response.tool_calls:
                messages.append({"role": "user", "content": NUDGE})
                continue
            assistant["tool_calls"] = [
                {"id": call.id, "type": "function", "function": {
                    "name": call.name, "arguments": json.dumps(call.arguments),
                }} for call in response.tool_calls
            ]
            for call in response.tool_calls:
                try:
                    _validate_arguments(call)
                    if call.name == "finish_task":
                        return call.arguments["final_message"]
                    result, detail = await _execute(session, call)
                    outcome = "failed" if (
                        result.get("ok") is False or result.get("exit_code", 0) != 0
                        or result.get("timed_out")
                    ) else "completed"
                    actions.append(f"{call.name} {detail[:300]} ({outcome})")
                except (TaskToolError, ValueError) as exc:
                    result = {"ok": False, "error": str(exc)}
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": _model_result(result)})
        return summary("Turn limit reached")

    def summary(reason: str) -> str:
        sections = [reason, last_text]
        if actions:
            sections.append("Tool actions:\n" + "\n".join(actions))
        if not last_text and not actions:
            sections.append("No deliverable tool actions completed.")
        return "\n\n".join(filter(None, sections))

    workers: list[asyncio.Task[Any]] = []
    try:
        session.limits = task["limits"]
        budget = float(os.environ.get("HARNESS_BUDGET_SEC", "1200"))
        task_limit = session.limits.get("agent_timeout_sec")
        effective_budget = budget if task_limit is None else min(budget, task_limit)
        receiver = asyncio.create_task(session.receive())
        agent = asyncio.create_task(work())
        cancel_waiter = asyncio.create_task(session.cancelled.wait())
        workers = [receiver, agent, cancel_waiter]
        done, _ = await asyncio.wait(
            [agent, cancel_waiter], timeout=max(0, effective_budget - 60),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if session.cancelled.is_set():
            raise TaskCancelled(session.cancel_reason)
        if agent in done:
            await session.done(agent.result())
        else:
            agent.cancel()
            await asyncio.gather(agent, return_exceptions=True)
            await session.done(summary("Work budget expired"))
    except TaskCancelled as exc:
        if workers:
            agent.cancel()
            await asyncio.gather(agent, return_exceptions=True)
        await session.done(summary(f"Task cancelled: {exc}"))
    except Exception as exc:
        await session.error(f"{type(exc).__name__}: {exc}")
    finally:
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
