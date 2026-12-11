#!/usr/bin/env python3
"""Build a clean B82 input manifest from independently validated synthetic questions."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from systems.b88_taxonomy_router.build_training_questions import extract


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def questions(path: Path) -> set[str]:
    if not path.exists():
        return set()
    result = set()
    for line in path.open():
        if not line.strip():
            continue
        row = json.loads(line)
        question = row.get("question")
        if question is None:
            question, _ = extract(row)
        result.add(normalized(question))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validated", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, action="append", default=[])
    ap.add_argument("--summary", type=Path, required=True)
    args = ap.parse_args()

    excluded = set().union(*(questions(path) for path in args.exclude))
    accepted, seen = [], set()
    stats = Counter()
    for path in sorted(args.validated.glob("*.json")):
        value = json.loads(path.read_text())
        stats["validated"] += 1
        stats[f"category_validated::{value.get('category')}"] += 1
        if not value.get("passed"):
            stats["failed_validation"] += 1
            continue
        question = str(value.get("question") or "").strip()
        answer = str(value.get("reference_answer") or "").strip()
        key = normalized(question)
        if not question or not answer:
            stats["empty_question_or_answer"] += 1
            continue
        if key in excluded:
            stats["excluded_overlap"] += 1
            continue
        if key in seen:
            stats["duplicate_question"] += 1
            continue
        seen.add(key)
        candidate_pages = value["candidate_pages"]
        known_ids = {page["id"] for page in candidate_pages}
        relevant = [page_id for page_id in value.get("relevant_page_ids", []) if page_id in known_ids]
        if not relevant:
            stats["missing_relevant_page"] += 1
            continue
        digest = hashlib.sha256((value["candidate_id"] + "\0" + question).encode()).hexdigest()[:20]
        accepted.append({
            "id": f"b89_synth_{digest}",
            "question_id": f"b89_synth_{digest}",
            "dataset": value["dataset"],
            "document_id": value["document_id"],
            "family_id": f"b89_synth::{value['seed_id']}",
            "question": question,
            "reference_answer": answer,
            "candidate_pages": candidate_pages,
            "relevant_page_ids": relevant,
            "source": "qwen35_27b_targeted_visual_teacher_independently_validated",
            "target_category": value["category"],
            "grounding_quote_or_values": value.get("grounding_quote_or_values"),
            "seed_id": value["seed_id"],
        })
        stats["accepted"] += 1
        stats[f"category_accepted::{value['category']}"] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in accepted))
    summary = {"output": str(args.output), "counts": dict(sorted(stats.items())), "excluded_questions": len(excluded)}
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
