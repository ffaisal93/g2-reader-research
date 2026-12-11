#!/usr/bin/env python3
"""Build isolated source manifests and exact balanced target specifications."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path


PLANS = ["single_hop", "bridge", "parallel", "compositional"]
CARDS = ["single", "pair", "multiple"]
FORMS = ["wh_question", "declarative_request", "yes_no_question"]
OPS = [
    "retrieval", "comparison_selection", "arithmetic", "counting_aggregation",
    "verification", "explanation", "mixed",
]


def image_parts(row: dict) -> list[str]:
    return [
        part["image"]
        for message in row["messages"]
        for part in message.get("content", [])
        if part.get("type") == "image"
    ]


def text_parts(message: dict) -> str:
    return "\n".join(
        str(part.get("text", ""))
        for part in message.get("content", [])
        if part.get("type") == "text"
    )


def old_question_answer(row: dict) -> tuple[str, str]:
    user = next(message for message in row["messages"] if message["role"] == "user")
    assistant = next(message for message in reversed(row["messages"]) if message["role"] == "assistant")
    match = re.search(r"Question:\s*(.+?)\s*$", text_parts(user), re.S)
    if not match:
        raise ValueError(f"question not found for {row.get('family_id')}")
    return match.group(1).strip(), text_parts(assistant).strip()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_docs(paths: list[Path], fallback: str) -> list[str]:
    values = {str(fallback).strip().casefold()}
    for path in paths:
        values.add(path.parent.name.strip().casefold())
        name = path.name.casefold()
        match = re.search(r"(?:slidevqa__|paper_tab__|spiqa__)?([a-z0-9][a-z0-9._-]{5,})", name)
        if match:
            values.add(match.group(1))
    return sorted(value for value in values if value)


def build_train(packet: Path) -> list[dict]:
    rows = []
    for index, line in enumerate((packet / "data/b47/train.jsonl").open()):
        raw = json.loads(line)
        question, answer = old_question_answer(raw)
        paths = [(packet / value).resolve() for value in image_parts(raw)]
        if len(paths) != 5 or not all(path.exists() for path in paths):
            raise RuntimeError(f"invalid training pages at row {index}")
        rows.append({
            "source_id": f"train_source_{index:04d}",
            "split": "train",
            "dataset": raw["dataset"],
            "document_id": raw["document_id"],
            "canonical_document_ids": canonical_docs(paths, raw["document_id"]),
            "family_id": raw.get("family_id"),
            "original_question": question,
            "original_answer": answer,
            "candidate_pages": [
                {"id": f"image_{number}", "path": str(path), "sha256": file_hash(path)}
                for number, path in enumerate(paths, 1)
            ],
        })
    return rows


def build_eval(packet: Path) -> list[dict]:
    rows = []
    source = packet / "data/complete1514/diagnostic.jsonl"
    for index, line in enumerate(source.open()):
        raw = json.loads(line)
        paths = [(packet / value).resolve() for value in raw["image_paths"]]
        if len(paths) != 5 or not all(path.exists() for path in paths):
            raise RuntimeError(f"invalid evaluation pages at row {index}")
        primary = paths[0].parent.name
        rows.append({
            "source_id": f"eval_source_{index:04d}",
            "split": "eval",
            "dataset": raw["dataset"],
            "document_id": primary,
            "canonical_document_ids": canonical_docs(paths, primary),
            "family_id": raw["question_id"],
            "original_question": raw["question"],
            "original_answer": raw["reference_answer"],
            "candidate_pages": [
                {"id": f"image_{number}", "path": str(path), "sha256": file_hash(path)}
                for number, path in enumerate(paths, 1)
            ],
        })
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def assign_operations(rows: list[dict], split: str, rng: random.Random) -> None:
    extras = {"retrieval", "comparison_selection"} if split == "train" else {"arithmetic", "explanation"}
    quota = {operation: 214 + int(operation in extras) for operation in OPS}

    def take(operation: str, predicate) -> None:
        candidates = [index for index, row in enumerate(rows) if "terminal_operation" not in row and predicate(row)]
        rng.shuffle(candidates)
        needed = quota[operation]
        if len(candidates) < needed:
            raise RuntimeError(f"not enough rows for {operation}: {len(candidates)} < {needed}")
        for index in candidates[:needed]:
            rows[index]["terminal_operation"] = operation

    take("verification", lambda row: row["question_form"] == "yes_no_question" and row["answer_cardinality"] == "single")
    take("counting_aggregation", lambda row: row["answer_cardinality"] == "multiple")
    take("mixed", lambda row: row["answer_cardinality"] == "pair")
    take("explanation", lambda row: row["answer_cardinality"] in {"pair", "multiple"})
    take("arithmetic", lambda row: row["question_form"] != "yes_no_question")
    remaining = [index for index, row in enumerate(rows) if "terminal_operation" not in row]
    rng.shuffle(remaining)
    for operation in ("retrieval", "comparison_selection"):
        for index in remaining[:quota[operation]]:
            rows[index]["terminal_operation"] = operation
        remaining = remaining[quota[operation]:]
    if remaining or any("terminal_operation" not in row for row in rows):
        raise RuntimeError("operation assignment incomplete")


def assign_planning(rows: list[dict], rng: random.Random) -> None:
    labels = [label for label in PLANS for _ in range(375)]
    rng.shuffle(labels)
    for row, label in zip(rows, labels):
        row["planning_structure"] = label
    preference = {
        "single_hop": {"retrieval": 4, "verification": 4, "explanation": 2, "comparison_selection": 1},
        "parallel": {"comparison_selection": 4, "arithmetic": 4, "counting_aggregation": 4, "retrieval": 1},
        "bridge": {"retrieval": 4, "comparison_selection": 4, "arithmetic": 4, "verification": 2},
        "compositional": {"mixed": 4, "counting_aggregation": 4, "explanation": 4, "arithmetic": 3},
    }

    def score(row: dict, label: str) -> int:
        value = preference[label].get(row["terminal_operation"], 0)
        if label == "bridge" and row["answer_cardinality"] == "single":
            value += 2
        if label == "compositional" and row["answer_cardinality"] != "single":
            value += 1
        return value

    for _ in range(250_000):
        left, right = rng.sample(range(len(rows)), 2)
        a, b = rows[left], rows[right]
        before = score(a, a["planning_structure"]) + score(b, b["planning_structure"])
        after = score(a, b["planning_structure"]) + score(b, a["planning_structure"])
        if after > before:
            a["planning_structure"], b["planning_structure"] = b["planning_structure"], a["planning_structure"]


def build_specs(split: str, sources: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    form_card = {
        "yes_no_question": {"single": 400, "pair": 100, "multiple": 0},
        "wh_question": {"single": 50, "pair": 200, "multiple": 250},
        "declarative_request": {"single": 50, "pair": 200, "multiple": 250},
    }
    for form, counts in form_card.items():
        for cardinality, count in counts.items():
            rows.extend({"question_form": form, "answer_cardinality": cardinality} for _ in range(count))
    rng.shuffle(rows)
    assign_operations(rows, split, rng)
    assign_planning(rows, rng)
    shuffled_sources = list(sources)
    rng.shuffle(shuffled_sources)
    for index, row in enumerate(rows):
        source = shuffled_sources[index % len(shuffled_sources)]
        row.update({
            "target_id": f"{split}_{index:04d}",
            "split": split,
            "required_answer_count": {"single": 1, "pair": 2, "multiple": None}[row["answer_cardinality"]],
            "source": source,
        })
    return rows


def counts(rows: list[dict], key: str) -> dict[str, int]:
    return dict(sorted(Counter(row[key] for row in rows).items()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-packet", type=Path, required=True)
    parser.add_argument("--eval-packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train = build_train(args.train_packet)
    evaluation = build_eval(args.eval_packet)

    eval_docs = {doc for row in evaluation for doc in row["canonical_document_ids"]}
    eval_hashes = {page["sha256"] for row in evaluation for page in row["candidate_pages"]}
    original_train_count = len(train)
    train = [
        row for row in train
        if not (set(row["canonical_document_ids"]) & eval_docs)
        and not ({page["sha256"] for page in row["candidate_pages"]} & eval_hashes)
    ]
    if len(train) < 500:
        raise RuntimeError(f"too few isolated training sources: {len(train)}")

    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "sources_train.jsonl", train)
    write_jsonl(args.output / "sources_eval.jsonl", evaluation)
    train_specs = build_specs("train", train, 90001)
    eval_specs = build_specs("eval", evaluation, 90002)
    write_jsonl(args.output / "targets_train.jsonl", train_specs)
    write_jsonl(args.output / "targets_eval.jsonl", eval_specs)

    report = {
        "status": "PASS",
        "source_counts": {
            "train_before_isolation": original_train_count,
            "train_after_isolation": len(train),
            "eval": len(evaluation),
        },
        "excluded_training_sources": original_train_count - len(train),
        "page_hash_overlap_after_isolation": len(
            {page["sha256"] for row in train for page in row["candidate_pages"]} & eval_hashes
        ),
        "document_id_overlap_after_isolation": len(
            {doc for row in train for doc in row["canonical_document_ids"]} & eval_docs
        ),
        "targets": {},
    }
    for split, rows in (("train", train_specs), ("eval", eval_specs)):
        report["targets"][split] = {
            "records": len(rows),
            "planning": counts(rows, "planning_structure"),
            "cardinality": counts(rows, "answer_cardinality"),
            "operation": counts(rows, "terminal_operation"),
            "question_form": counts(rows, "question_form"),
            "datasets": dict(sorted(Counter(row["source"]["dataset"] for row in rows).items())),
            "max_source_reuse": max(Counter(row["source"]["source_id"] for row in rows).values()),
        }
    (args.output / "SOURCE_AUDIT.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
