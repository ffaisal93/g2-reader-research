#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from common.evaluation.score_answers import exact_match, word_f1  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=int, default=100)
    args = parser.parse_args()
    rows = [json.loads(p.read_text()) for p in sorted((args.output / "records").glob("*.json"))]
    arms = sorted(rows[0]["answers"]) if rows else []
    summary = {"status": "PASS" if len(rows) == args.expected else "FAIL", "records": len(rows), "arms": {}}
    for arm in arms:
        answers = [row["answers"][arm]["answer"] for row in rows]
        refs = [row["reference_answer"] for row in rows]
        summary["arms"][arm] = {
            "exact_match": sum(exact_match(a, r) for a, r in zip(answers, refs)) / len(rows),
            "mean_word_f1": sum(word_f1(a, r) for a, r in zip(answers, refs)) / len(rows),
        }
    (args.output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
