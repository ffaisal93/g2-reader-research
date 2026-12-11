#!/usr/bin/env python3
"""Audit generated B90 records and publish final balanced datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def marginal(rows: list[dict], key: str) -> dict[str, int]:
    return dict(sorted(Counter(row[key] for row in rows).items()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    targets = {}
    for split in ("train", "eval"):
        for line in (args.manifests / f"targets_{split}.jsonl").open():
            row = json.loads(line)
            targets[row["target_id"]] = row
    rows = []
    missing = []
    for target_id in sorted(targets):
        split = targets[target_id]["split"]
        path = args.records / split / f"{target_id}.json"
        if not path.exists():
            missing.append(target_id)
        else:
            rows.append(json.loads(path.read_text()))

    errors = []
    if missing:
        errors.append(f"missing records: {len(missing)}")
    if len(rows) != 3000:
        errors.append(f"record count is {len(rows)}, expected 3000")
    if len({row["question_id"] for row in rows}) != len(rows):
        errors.append("duplicate question IDs")
    normalized = [normalize(row["question"]) for row in rows]
    duplicate_questions = [key for key, value in Counter(normalized).items() if value > 1]
    if duplicate_questions:
        errors.append(f"exact normalized duplicate questions: {len(duplicate_questions)}")

    expected = {
        "planning_structure": {"bridge": 375, "compositional": 375, "parallel": 375, "single_hop": 375},
        "answer_cardinality": {"multiple": 500, "pair": 500, "single": 500},
        "question_form": {"declarative_request": 500, "wh_question": 500, "yes_no_question": 500},
    }
    operations = {
        "train": {"arithmetic": 214, "comparison_selection": 215, "counting_aggregation": 214,
                  "explanation": 214, "mixed": 214, "retrieval": 215, "verification": 214},
        "eval": {"arithmetic": 215, "comparison_selection": 214, "counting_aggregation": 214,
                 "explanation": 215, "mixed": 214, "retrieval": 214, "verification": 214},
    }
    split_rows = {split: sorted([row for row in rows if row["split"] == split], key=lambda row: row["target_id"])
                  for split in ("train", "eval")}
    for split, values in split_rows.items():
        if len(values) != 1500:
            errors.append(f"{split} count is {len(values)}")
        for key, quota in expected.items():
            if marginal(values, key) != quota:
                errors.append(f"{split} {key} quota mismatch")
        if marginal(values, "terminal_operation") != operations[split]:
            errors.append(f"{split} terminal_operation quota mismatch")
        for row in values:
            target = targets[row["target_id"]]
            for key in ("planning_structure", "answer_cardinality", "required_answer_count",
                        "terminal_operation", "question_form"):
                if row[key] != target[key]:
                    errors.append(f"target mismatch: {row['target_id']} {key}")
            if not row.get("validation", {}).get("pass"):
                errors.append(f"validation not passed: {row['target_id']}")
            available = {page["id"] for page in row["candidate_pages"]}
            if not row["relevant_page_ids"] or not set(row["relevant_page_ids"]) <= available:
                errors.append(f"invalid relevant pages: {row['target_id']}")
            if any(evidence.get("page_id") not in available for evidence in row["evidence"]):
                errors.append(f"invalid evidence page: {row['target_id']}")

    train_docs = {doc for row in split_rows["train"] for doc in row["canonical_document_ids"]}
    eval_docs = {doc for row in split_rows["eval"] for doc in row["canonical_document_ids"]}
    document_overlap = train_docs & eval_docs
    if document_overlap:
        errors.append(f"canonical document overlap: {len(document_overlap)}")
    train_hashes = {page["sha256"] for row in split_rows["train"] for page in row["candidate_pages"]}
    eval_hashes = {page["sha256"] for row in split_rows["eval"] for page in row["candidate_pages"]}
    page_overlap = train_hashes & eval_hashes
    if page_overlap:
        errors.append(f"page hash overlap: {len(page_overlap)}")

    path_hash_cache = {}
    bad_page_hashes = []
    for row in rows:
        for page in row["candidate_pages"]:
            path = Path(page["path"])
            if not path.exists():
                bad_page_hashes.append(str(path))
                continue
            if path not in path_hash_cache:
                path_hash_cache[path] = file_hash(path)
            if path_hash_cache[path] != page["sha256"]:
                bad_page_hashes.append(str(path))
    if bad_page_hashes:
        errors.append(f"missing or changed source pages: {len(set(bad_page_hashes))}")

    near_duplicates = []
    if len(rows) >= 2:
        matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1).fit_transform(
            [row["question"] for row in rows]
        )
        neighbor_count = min(8, len(rows))
        distances, indices = NearestNeighbors(
            n_neighbors=neighbor_count, metric="cosine", algorithm="brute"
        ).fit(matrix).kneighbors(matrix)
        seen_pairs = set()
        for index, (row_distances, row_neighbors) in enumerate(zip(distances, indices)):
            for distance, neighbor in zip(row_distances, row_neighbors):
                neighbor = int(neighbor)
                if neighbor == index:
                    continue
                similarity = 1.0 - float(distance)
                if similarity < 0.90:
                    continue
                pair = tuple(sorted((index, neighbor)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                near_duplicates.append({
                    "similarity": similarity,
                    "left_target_id": rows[pair[0]]["target_id"],
                    "right_target_id": rows[pair[1]]["target_id"],
                    "left_question": rows[pair[0]]["question"],
                    "right_question": rows[pair[1]]["question"],
                })
    if near_duplicates:
        errors.append(f"near-duplicate pairs at cosine >=0.90: {len(near_duplicates)}")
    write_jsonl(args.output / "NEAR_DUPLICATES.jsonl", near_duplicates)

    if not errors:
        write_jsonl(args.output / "train.jsonl", split_rows["train"])
        write_jsonl(args.output / "eval.jsonl", split_rows["eval"])
    validation = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "missing_target_ids": missing,
        "records": len(rows),
        "unique_question_ids": len({row["question_id"] for row in rows}),
        "exact_duplicate_questions": len(duplicate_questions),
        "near_duplicate_pairs": len(near_duplicates),
        "document_overlap": len(document_overlap),
        "page_hash_overlap": len(page_overlap),
        "source_pages_checked": len(path_hash_cache),
        "bad_source_pages": len(set(bad_page_hashes)),
    }
    (args.output / "VALIDATION.json").write_text(json.dumps(validation, indent=2) + "\n")
    summary = {
        "status": validation["status"],
        "train_records": len(split_rows["train"]),
        "eval_records": len(split_rows["eval"]),
        "teacher_model": "Qwen3.5-27B",
        "train": {
            "planning": marginal(split_rows["train"], "planning_structure"),
            "cardinality": marginal(split_rows["train"], "answer_cardinality"),
            "operation": marginal(split_rows["train"], "terminal_operation"),
            "question_form": marginal(split_rows["train"], "question_form"),
            "datasets": marginal(split_rows["train"], "dataset"),
        },
        "eval": {
            "planning": marginal(split_rows["eval"], "planning_structure"),
            "cardinality": marginal(split_rows["eval"], "answer_cardinality"),
            "operation": marginal(split_rows["eval"], "terminal_operation"),
            "question_form": marginal(split_rows["eval"], "question_form"),
            "datasets": marginal(split_rows["eval"], "dataset"),
        },
        "validation": validation,
    }
    (args.output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if errors:
        raise SystemExit("final audit failed")


if __name__ == "__main__":
    main()
