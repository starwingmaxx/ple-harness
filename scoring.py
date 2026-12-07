"""Load and summarize normalized task scores from development runs."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

Record = dict[str, Any]
FIELDS = {
    "task_id": "id",
    "discipline": "domain",
    "grading": "grading",
    "model": "model",
    "score": "reward",
    "cost_usd": "cost",
    "runtime_sec": "duration_sec",
}


def load_records(source: str | Path | list[Record] | Record) -> list[Record]:
    """Load records from a JSON file, direct child JSON files, or a container."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            return [record for file in sorted(path.glob("*.json")) if file.is_file()
                    for record in load_records(file)]
        return load_records(json.loads(path.read_text(encoding="utf-8")))
    if isinstance(source, dict):
        for key in ("tasks", "results"):
            if isinstance(source.get(key), list):
                return load_records(source[key])
    if isinstance(source, list) and all(isinstance(record, dict) for record in source):
        return source
    raise ValueError("Expected a list of task records or a tasks/results container")


def _normalized(record: Record) -> Record:
    return {key: record.get(key, record.get(alias)) for key, alias in FIELDS.items()}


def _number(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _stats(records: list[Record]) -> Record:
    valid = [record for record in records
             if _number(record["score"]) and 0 <= record["score"] <= 1]
    scores = [record["score"] for record in valid]
    costs = [record["cost_usd"] for record in valid if _number(record["cost_usd"])]
    runtimes = [record["runtime_sec"] for record in valid if _number(record["runtime_sec"])]
    return {
        "count": len(valid),
        "invalid": len(records) - len(valid),
        "mean_score": mean(scores) if scores else 0,
        "median_score": median(scores) if scores else 0,
        "total_cost_usd": sum(costs),
        "cost_count": len(costs),
        "mean_cost_usd": mean(costs) if costs else 0,
        "runtime_count": len(runtimes),
        "mean_runtime_sec": mean(runtimes) if runtimes else 0,
    }


def summarize(records: list[Record]) -> Record:
    """Return overall and grouped statistics for records with valid scores."""
    normalized = [_normalized(record) for record in records]
    summary = _stats(normalized)
    for field in ("discipline", "grading"):
        groups: dict[str, list[Record]] = defaultdict(list)
        for record in normalized:
            value = record[field]
            groups["unknown" if value is None else str(value)].append(record)
        summary[f"by_{field}"] = {name: _stats(group) for name, group in groups.items()}
    return summary


def main() -> None:
    """Print a summary and optionally write JSON and per-task CSV files."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("summarize")
    command.add_argument("path", type=Path)
    command.add_argument("--out", type=Path)
    command.add_argument("--csv", type=Path)
    args = parser.parse_args()
    records = load_records(args.path)
    output = json.dumps(summarize(records), indent=2) + "\n"
    print(output, end="")
    if args.out is not None:
        args.out.write_text(output, encoding="utf-8")
    if args.csv is not None:
        with args.csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(FIELDS))
            writer.writeheader()
            writer.writerows(_normalized(record) for record in records)


if __name__ == "__main__":
    main()
