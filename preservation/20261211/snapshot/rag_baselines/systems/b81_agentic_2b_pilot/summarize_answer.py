#!/usr/bin/env python3
"""Summarize deterministic answer metrics for one B81 pilot arm."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from common.evaluation.score_answers import exact_match, word_f1  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    rows = [json.loads(path.read_text()) for path in sorted((args.output / "records").glob("*.json"))]
    em = [exact_match(row["answer"], row["reference_answer"]) for row in rows]
    f1 = [word_f1(row["answer"], row["reference_answer"]) for row in rows]
    summary = {
        "status": "PASS" if len(rows) == args.expected else "FAIL",
        "records": len(rows), "expected": args.expected,
        "exact_match_count": sum(em), "exact_match_rate": sum(em) / len(rows) if rows else 0,
        "mean_word_f1": sum(f1) / len(rows) if rows else 0,
        "datasets": dict(sorted(Counter(row["dataset"] for row in rows).items())),
    }
    (args.output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
