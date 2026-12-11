#!/usr/bin/env python3
"""Summarize B83 complete1514 judgments and compare them pairwise with B47."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


FIELDS = ("correct", "factually_correct", "complete")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def load_judgments(directory: Path, arm: str) -> dict[str, dict]:
    rows = {}
    for path in directory.glob(f"{arm}__*.json"):
        row = json.loads(path.read_text())
        rows[row["question_id"]] = row
    return rows


def semantic_summary(ids: list[str], judgments: dict[str, dict]) -> dict:
    result = {"records": len(ids)}
    for field in FIELDS:
        count = sum(bool(judgments[qid]["judge"][field]) for qid in ids)
        result[field] = {"count": count, "rate": count / len(ids)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--b83-judgments", type=Path, required=True)
    parser.add_argument("--b47-judgments", type=Path, required=True)
    parser.add_argument("--b83-deterministic", type=Path, required=True)
    parser.add_argument("--b47-metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sources = read_jsonl(args.diagnostic)
    expected = {row["question_id"] for row in sources}
    if len(expected) != len(sources):
        raise RuntimeError("diagnostic has duplicate question IDs")
    b83 = load_judgments(args.b83_judgments, "b83")
    b47 = load_judgments(args.b47_judgments, "b47")
    for name, found in (("b83", set(b83)), ("b47", set(b47))):
        missing, extra = expected - found, found - expected
        if missing or extra:
            raise RuntimeError(f"{name}: missing={len(missing)} extra={len(extra)}")

    groups = defaultdict(list)
    for row in sources:
        groups["all"].append(row["question_id"])
        groups[row["dataset"]].append(row["question_id"])

    semantic = {}
    paired = {}
    for group, ids in sorted(groups.items()):
        semantic[group] = {
            "b47": semantic_summary(ids, b47),
            "b83": semantic_summary(ids, b83),
        }
        paired[group] = {}
        for field in FIELDS:
            gain = sum(not b47[q]["judge"][field] and b83[q]["judge"][field] for q in ids)
            loss = sum(b47[q]["judge"][field] and not b83[q]["judge"][field] for q in ids)
            paired[group][field] = {
                "b83_gains": gain,
                "b83_losses": loss,
                "ties": len(ids) - gain - loss,
                "net": gain - loss,
            }

    result = {
        "status": "PASS",
        "suite": "complete1514",
        "records": len(sources),
        "judge_model": "Qwen3.5-27B",
        "deterministic": {
            "b47": json.loads(args.b47_metrics.read_text()),
            "b83": json.loads(args.b83_deterministic.read_text()),
        },
        "semantic": semantic,
        "paired": paired,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["semantic"]["all"], indent=2))
    print(json.dumps(result["paired"]["all"], indent=2))


if __name__ == "__main__":
    main()
