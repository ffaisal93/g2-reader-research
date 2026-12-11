#!/usr/bin/env python3
"""Deterministic and latency summary for selected B82 on complete1514."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from common.evaluation.score_answers import exact_match, word_f1  # noqa: E402


def metrics(rows):
    return {
        "questions": len(rows),
        "exact_match_count": sum(exact_match(r["answer"], r["reference_answer"]) for r in rows),
        "exact_match_rate": sum(exact_match(r["answer"], r["reference_answer"]) for r in rows) / len(rows),
        "mean_word_f1": sum(word_f1(r["answer"], r["reference_answer"]) for r in rows) / len(rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=int, default=1514)
    args = parser.parse_args()
    rows = [json.loads(path.read_text()) for path in sorted((args.output / "records").glob("*.json"))]
    ids = [row["id"] for row in rows]
    if len(rows) != args.expected or len(set(ids)) != args.expected:
        raise SystemExit(f"expected {args.expected} unique rows, found {len(rows)}/{len(set(ids))}")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"]].append(row)
    stage_names = ("direct", "search", "locate", "ground", "solve")
    stage_means = {name: statistics.mean(row["generation"][name]["latency_seconds"] for row in rows)
                   for name in stage_names}
    # Direct and search execute concurrently; later stages are sequential.
    totals = [max(row["generation"]["direct"]["latency_seconds"], row["generation"]["search"]["latency_seconds"])
              + sum(row["generation"][name]["latency_seconds"] for name in ("locate", "ground", "solve"))
              for row in rows]
    summary = {
        "status": "PASS", "suite": "complete1514", "records": len(rows),
        "deterministic": {"all": metrics(rows), **{name: metrics(grouped[name]) for name in sorted(grouped)}},
        "latency_seconds": {"mean_end_to_end": statistics.mean(totals),
                            "median_end_to_end": statistics.median(totals), "mean_by_stage": stage_means},
    }
    (args.output / "DETERMINISTIC_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
