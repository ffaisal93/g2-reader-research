#!/usr/bin/env python3
"""Build strict 3-of-5 taxonomy consensus and an adjudication queue."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_votes(root: Path, taxonomy: str, qid: str) -> list[dict]:
    votes = []
    for replicate in range(5):
        path = root / taxonomy / f"run_{replicate}" / "records" / f"{qid}.json"
        if not path.exists():
            raise RuntimeError(f"missing vote: {path}")
        votes.append(json.loads(path.read_text()))
    return votes


def majority(values: list) -> tuple[object | None, int]:
    counts = Counter(values)
    value, count = counts.most_common(1)[0]
    return (value if count >= 3 else None), count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--votes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.diagnostic.open() if line.strip()]
    if len(rows) != 1514:
        raise SystemExit(f"expected 1514 questions, found {len(rows)}")
    args.output.mkdir(parents=True, exist_ok=True)

    final_rows = []
    unresolved = []
    planning_counts = Counter()
    cardinality_counts = Counter()
    planning_agreement = Counter()
    cardinality_agreement = Counter()
    for source in rows:
        qid = source["question_id"]
        planning_votes = load_votes(args.votes, "planning", qid)
        cardinality_votes = load_votes(args.votes, "cardinality", qid)
        planning_values = [row["annotation"]["planning_structure"] for row in planning_votes]
        cardinality_values = [row["annotation"]["answer_cardinality"] for row in cardinality_votes]
        planning_label, planning_n = majority(planning_values)
        cardinality_label, cardinality_n = majority(cardinality_values)
        counts_for_winner = [
            row["annotation"]["required_answer_count"]
            for row in cardinality_votes
            if row["annotation"]["answer_cardinality"] == cardinality_label
        ] if cardinality_label else []
        answer_count, answer_count_n = majority(counts_for_winner) if counts_for_winner else (None, 0)
        if cardinality_label == "single":
            answer_count, answer_count_n = 1, cardinality_n
        elif cardinality_label == "pair":
            answer_count, answer_count_n = 2, cardinality_n
        elif cardinality_label == "multiple" and answer_count_n < 3:
            answer_count = None

        record = {
            "question_id": qid,
            "dataset": source["dataset"],
            "planning_structure": planning_label,
            "answer_cardinality": cardinality_label,
            "required_answer_count": answer_count,
            "consensus": {
                "planning_votes_for_winner": planning_n,
                "cardinality_votes_for_winner": cardinality_n,
                "required_answer_count_votes_for_winner": answer_count_n,
            },
            "votes": {
                "planning": planning_values,
                "cardinality": cardinality_values,
                "required_answer_count": [
                    row["annotation"]["required_answer_count"] for row in cardinality_votes
                ],
            },
            "needs_adjudication": planning_label is None or cardinality_label is None,
        }
        final_rows.append(record)
        planning_agreement[planning_n] += 1
        cardinality_agreement[cardinality_n] += 1
        if planning_label is not None:
            planning_counts[planning_label] += 1
        if cardinality_label is not None:
            cardinality_counts[cardinality_label] += 1
        if record["needs_adjudication"]:
            unresolved.append({**record, "question": source["question"]})

    taxonomy_path = args.output / "taxonomy.jsonl"
    taxonomy_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in final_rows))
    unresolved_path = args.output / "NEEDS_ADJUDICATION.jsonl"
    unresolved_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in unresolved))
    summary = {
        "status": "PASS" if not unresolved else "NEEDS_ADJUDICATION",
        "questions": len(final_rows),
        "panel_size_per_taxonomy": 5,
        "strict_majority_required": 3,
        "unresolved_questions": len(unresolved),
        "planning_counts": dict(planning_counts),
        "cardinality_counts": dict(cardinality_counts),
        "planning_agreement": {str(key): value for key, value in sorted(planning_agreement.items())},
        "cardinality_agreement": {str(key): value for key, value in sorted(cardinality_agreement.items())},
    }
    (args.output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
