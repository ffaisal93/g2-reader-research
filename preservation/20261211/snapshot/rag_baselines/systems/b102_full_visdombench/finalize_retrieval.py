#!/usr/bin/env python3
"""Audit retrieval coverage and materialize the missing-757 diagnostic file."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=pathlib.Path, required=True)
    parser.add_argument("--records", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()

    source = [json.loads(line) for line in args.questions.open()]
    found = {}
    for path in args.records.glob("*.json"):
        row = json.loads(path.read_text())
        found[row["question_id"]] = row
    expected_ids = {row["question_id"] for row in source}
    if set(found) != expected_ids:
        missing = sorted(expected_ids - set(found))
        extra = sorted(set(found) - expected_ids)
        raise RuntimeError(f"Retrieval ID mismatch: missing={missing[:3]} extra={extra[:3]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    majority = rank1 = 0
    by_dataset = {}
    with args.output.open("w", encoding="utf-8") as handle:
        for original in source:
            row = found[original["question_id"]]
            docs = [item["document"] for item in row["retrieval"]]
            majority += sum(doc == row["target_document"] for doc in docs) >= 3
            rank1 += docs[0] == row["target_document"]
            stats = by_dataset.setdefault(row["dataset"], {"questions": 0, "majority_target": 0, "rank1_target": 0})
            stats["questions"] += 1
            stats["majority_target"] += int(sum(doc == row["target_document"] for doc in docs) >= 3)
            stats["rank1_target"] += int(docs[0] == row["target_document"])
            diagnostic = {
                "question_id": row["question_id"],
                "id": row["question_id"],
                "dataset": row["dataset"],
                "question": row["question"],
                "reference_answer": row["reference_answer"],
                "image_paths": row["image_paths"],
                "candidate_pages": [
                    {
                        "id": f"image_{index}",
                        "path": path,
                        "sha256": hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(),
                    }
                    for index, path in enumerate(row["image_paths"], start=1)
                ],
            }
            handle.write(json.dumps(diagnostic, ensure_ascii=False) + "\n")

    summary = {
        "status": "PASS",
        "questions": len(source),
        "top5_coverage": sum(len(found[row["question_id"]]["image_paths"]) == 5 for row in source),
        "target_document_majority": majority,
        "target_document_rank1": rank1,
        "by_dataset": by_dataset,
    }
    (args.output.parent / "RETRIEVAL_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
