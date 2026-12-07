"""Verify scoring math, groupings, validation, and input containers."""

import json
from pathlib import Path
from typing import Any

import pytest

from scoring import load_records, summarize


def test_summary() -> None:
    summary = summarize([
        {"task_id": "a", "score": 0.2, "discipline": "civil", "grading": "file", "cost_usd": 1},
        {"id": "b", "reward": 0.4, "domain": "civil", "grading": "command", "duration_sec": 4},
        {"id": "c", "score": 0.9, "domain": "electrical", "grading": "file",
         "cost": 3, "runtime_sec": 10},
        {"id": "d", "score": 1.5, "discipline": "civil", "grading": "file", "cost_usd": 100},
        {"id": "e", "score": True},
        {"id": "f"},
        {"id": "g", "score": "0.5"},
        {"id": "h", "score": float("nan")},
    ])
    assert summary["count"] == 3
    assert summary["invalid"] == 5
    assert summary["mean_score"] == pytest.approx(0.5)
    assert summary["median_score"] == 0.4
    assert summary["total_cost_usd"] == 4
    assert summary["mean_cost_usd"] == 2
    assert summary["mean_runtime_sec"] == 7
    assert summary["cost_count"] == summary["runtime_count"] == 2
    assert summary["by_discipline"]["civil"]["mean_score"] == pytest.approx(0.3)
    assert summary["by_discipline"]["civil"]["invalid"] == 1
    assert summary["by_grading"]["file"]["count"] == 2
    assert summary["by_grading"]["file"]["mean_score"] == pytest.approx(0.55)


@pytest.mark.parametrize("key", [None, "tasks", "results"])
def test_load_records(tmp_path: Path, key: str | None) -> None:
    records = [{"task_id": "abc", "score": 0.5}]
    data: Any = records if key is None else {key: records}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_records(data) == records
    assert load_records(path) == records
    assert load_records(tmp_path) == records
