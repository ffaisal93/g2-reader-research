#!/usr/bin/env python3
"""Resolve strict-majority gaps with an independent deterministic adjudication."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--adjudication", type=Path, required=True)
    args = parser.parse_args()

    taxonomy_path = args.results / "taxonomy.jsonl"
    rows = load(taxonomy_path)
    unresolved_ids = {
        row["question_id"] for row in load(args.results / "NEEDS_ADJUDICATION.jsonl")
    }
    if len(unresolved_ids) != 7:
        raise SystemExit(f"expected 7 unresolved questions, found {len(unresolved_ids)}")

    original_path = args.results / "taxonomy_pre_adjudication.jsonl"
    if not original_path.exists():
        original_path.write_text(taxonomy_path.read_text())

    for row in rows:
        qid = row["question_id"]
        if qid not in unresolved_ids:
            continue
        resolved = {}
        if row["planning_structure"] is None:
            record = json.loads(
                (args.adjudication / "planning" / "records" / f"{qid}.json").read_text()
            )
            row["planning_structure"] = record["annotation"]["planning_structure"]
            resolved["planning"] = record["annotation"]
        if row["answer_cardinality"] is None:
            record = json.loads(
                (args.adjudication / "cardinality" / "records" / f"{qid}.json").read_text()
            )
            row["answer_cardinality"] = record["annotation"]["answer_cardinality"]
            row["required_answer_count"] = record["annotation"]["required_answer_count"]
            resolved["cardinality"] = record["annotation"]
        row["adjudication"] = {
            "method": "independent deterministic Qwen3.5-27B question-only judgment",
            "resolved": resolved,
        }
        row["needs_adjudication"] = False

    if any(row["planning_structure"] is None or row["answer_cardinality"] is None for row in rows):
        raise SystemExit("adjudication left null labels")
    taxonomy_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )

    previous = json.loads((args.results / "SUMMARY.json").read_text())
    summary = {
        **previous,
        "status": "PASS",
        "unresolved_questions": 0,
        "adjudicated_questions": len(unresolved_ids),
        "planning_counts": dict(Counter(row["planning_structure"] for row in rows)),
        "cardinality_counts": dict(Counter(row["answer_cardinality"] for row in rows)),
        "adjudication_method": "independent deterministic Qwen3.5-27B question-only judgment",
    }
    (args.results / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
