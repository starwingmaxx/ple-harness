"""WebSocket entry point for the Phase 1 harness."""

import asyncio
import os
import sys

import websockets
from websockets.asyncio.server import ServerConnection

from harness import MAX_FRAME, run_task
from model_client import ModelClient, ModelConfig


async def handle(ws: ServerConnection) -> None:
    """Run the evaluator session with a model client configured from the environment."""
    try:
        await run_task(ws, lambda: ModelClient(ModelConfig.from_env()))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)


async def _serve() -> None:
    port = int(os.environ.get("PORT", "8765"))
    async with websockets.serve(handle, "0.0.0.0", port, max_size=MAX_FRAME,
                                ping_interval=None) as server:
        await server.serve_forever()


def main() -> None:
    """Start the evaluator WebSocket server."""
    asyncio.run(_serve())


if __name__ == "__main__":
    main()
