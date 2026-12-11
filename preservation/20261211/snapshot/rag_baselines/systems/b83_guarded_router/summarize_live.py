#!/usr/bin/env python3
"""Deterministic summary for a live B83 run."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from common.evaluation.score_answers import exact_match, word_f1  # noqa: E402


def score(rows: list[dict]) -> dict:
    em = sum(exact_match(row["answer"], row["reference_answer"]) for row in rows)
    return {"questions": len(rows), "exact_match_count": em, "exact_match_rate": em / len(rows),
            "mean_word_f1": sum(word_f1(row["answer"], row["reference_answer"]) for row in rows) / len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=int, default=1514)
    args = parser.parse_args()
    rows = [json.loads(path.read_text()) for path in (args.output / "records").glob("*.json")]
    if len(rows) != args.expected or len({row["id"] for row in rows}) != args.expected:
        raise RuntimeError(f"expected {args.expected} unique records; got {len(rows)}")
    groups = defaultdict(list)
    for row in rows:
        groups["all"].append(row); groups[row["dataset"]].append(row)
    result = {"status": "PASS", "records": len(rows),
              "route_counts": dict(Counter(row["route_reason"] for row in rows)),
              "deterministic": {name: score(values) for name, values in groups.items()}}
    (args.output / "DETERMINISTIC_SUMMARY.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
