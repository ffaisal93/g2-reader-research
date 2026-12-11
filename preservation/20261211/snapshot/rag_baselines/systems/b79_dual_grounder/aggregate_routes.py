#!/usr/bin/env python3
"""Summarize B79 visual- and text-route grounding behavior."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def summarize(records: Path, expected: set[str], arm: str, judgments: dict[tuple[str, str], dict]) -> dict:
    rows = []
    for path in records.glob("*.json"):
        row = json.loads(path.read_text())
        if row.get("question_id") in expected:
            rows.append(row)
    exact = 0
    usable = 0
    references = 0
    datasets = Counter()
    for row in rows:
        datasets[row.get("dataset", "unknown")] += 1
        raw = row.get("raw_answer", "")
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if len(lines) == 2 and lines[0].lower().startswith("evidence:") and lines[1].lower().startswith("reference:"):
            exact += 1
        normalized = row.get("answer", "")
        normalized_lines = [line.strip() for line in normalized.splitlines() if line.strip()]
        evidence = normalized_lines[0][len("evidence:"):].strip() if normalized_lines and normalized_lines[0].lower().startswith("evidence:") else ""
        reference = normalized_lines[1][len("reference:"):].strip() if len(normalized_lines) > 1 and normalized_lines[1].lower().startswith("reference:") else ""
        usable += bool(evidence)
        references += bool(reference)
    judged = [judgments[(arm, row["question_id"])] for row in rows if (arm, row["question_id"]) in judgments]
    return {
        "expected": len(expected),
        "records": len(rows),
        "coverage": len(rows) / len(expected) if expected else 0.0,
        "exact_two_line_outputs": exact,
        "exact_two_line_rate": exact / len(rows) if rows else 0.0,
        "usable_evidence_outputs": usable,
        "usable_evidence_rate": usable / len(rows) if rows else 0.0,
        "nonempty_references": references,
        "nonempty_reference_rate": references / len(rows) if rows else 0.0,
        "semantic_valid": len(judged),
        "semantic_strict_correct": sum(row.get("correct", False) for row in judged),
        "semantic_factually_correct": sum(row.get("factually_correct", False) for row in judged),
        "semantic_complete": sum(row.get("complete", False) for row in judged),
        "datasets": dict(sorted(datasets.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--visual-records", type=Path, required=True)
    parser.add_argument("--text-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--semantic", type=Path)
    args = parser.parse_args()
    questions = json.loads(args.selection.read_text())["questions"]
    expected = {row["question_id"] for row in questions}
    judgments = {}
    if args.semantic and args.semantic.exists():
        for line in args.semantic.read_text().splitlines():
            row = json.loads(line)
            judgments[(row["arm"], row["question_id"])] = row["judge"]
    result = {
        "questions": len(expected),
        "visual_route": summarize(args.visual_records, expected, "b79_visual_ground", judgments),
        "text_route": summarize(args.text_records, expected, "b79_text_ground", judgments),
        "note": "B79 is an evidence grounder; final-answer accuracy is measured for B80, B40, and B47.",
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
