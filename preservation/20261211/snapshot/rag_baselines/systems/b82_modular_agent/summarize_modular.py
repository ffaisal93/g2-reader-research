#!/usr/bin/env python3
"""Summarize deterministic final-answer and location metrics for B82."""

from __future__ import annotations

import argparse
import json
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
    exact_location = [set(row["predicted_page_ids"]) == set(row["relevant_page_ids"]) for row in rows]
    location_recall = [set(row["relevant_page_ids"]) <= set(row["predicted_page_ids"]) for row in rows]
    summary = {
        "status": "PASS" if len(rows) == args.expected else "FAIL", "records": len(rows), "expected": args.expected,
        "exact_match_count": sum(em), "exact_match_rate": sum(em) / len(rows) if rows else 0,
        "mean_word_f1": sum(f1) / len(rows) if rows else 0,
        "location_exact_count": sum(exact_location), "location_exact_rate": sum(exact_location) / len(rows) if rows else 0,
        "location_recall_count": sum(location_recall), "location_recall_rate": sum(location_recall) / len(rows) if rows else 0,
        "fallback_all_pages": sum(len(row["predicted_page_ids"]) == 5 for row in rows),
        "mean_atomic_questions": sum(len(row["reading_questions"]) for row in rows) / len(rows) if rows else 0,
    }
    (args.output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
