# PLE harness

`serve.py` accepts one evaluator task per WebSocket connection.
`TaskSession` matches evaluator replies to file, shell, and HTTP requests,
limits the connection to eight outstanding requests, and signals cancellation
to the agent loop. The loop inventories the working directory, calls
`ModelClient` for completions, and runs requested tools sequentially through
the evaluator. It reports token usage after each completion and sends a
terminal frame when the task ends.

For development runs, `scoring.py` loads normalized evaluator records and
summarizes scores, costs, and runtimes overall and by discipline and grading.

## Configuration

| Variable | Default or fallback | Purpose |
| --- | --- | --- |
| `PORT` | `8765` | WebSocket port on `0.0.0.0` |
| `MODEL_BASE_URL` | `OPENAI_BASE_URL`, then `https://api.openai.com/v1` | API root before `/chat/completions` |
| `MODEL_API_KEY` | `OPENAI_API_KEY`, then empty | Optional bearer token |
| `MODEL_API` | Unset | Full submission model ID reported in usage |
| `MODEL_API_MODEL` | `MODEL_API` without the `google-cloud/` prefix, then `gemini-4-neon` | Model name sent to the API |
| `HARNESS_BUDGET_SEC` | `1200` | Budget cap in seconds, including a 60-second finishing reserve |
| `HARNESS_MAX_TURNS` | `80` | Maximum model calls per task |

## Running and testing

From `harness/`, use Python 3.12:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

The tests use temporary directories and loopback-only HTTP and WebSocket
servers. Start the server with `python serve.py`. Summarize a development
run with `python scoring.py summarize runs/ --out summary.json --csv tasks.csv`.

## Phase 1 scope

Phase 1 implements the evaluator protocol, agent loop, model wrapper, and
development scoring. The MCP tool bridge, document digest, and budget tuning
are planned for later phases.
