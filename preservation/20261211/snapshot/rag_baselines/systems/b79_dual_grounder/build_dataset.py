#!/usr/bin/env python3
"""Build an audited visual-plus-text grounding SFT dataset.

The source datasets remain immutable. Text records receive the common
``<ground>`` control suffix only in this derived dataset.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


TEXT_SYSTEM = (
    "You are an evidence-grounding model. The user supplies seven retrieved text chunks "
    "and a question ending with <ground>. Do not return the final answer. Select relevant "
    "chunks and ignore distractors. Return exactly two lines: evidence: [the textual source "
    "facts needed to answer] and reference: [the retrieved rank and visible section, table, "
    "figure, page marker, or distinctive phrase]. For a derived question, state the source "
    "facts without calculating, counting, selecting, ranking, or otherwise deriving the "
    "result. Return no other text."
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    # Iterate by physical lines. str.splitlines() also splits OCR control characters such
    # as U+0085 that can legally occur inside a JSON string.
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_parts(message: dict[str, Any]) -> list[dict[str, Any]]:
    return [part for part in message.get("content", []) if part.get("type") == "text"]


def validate_target(row: dict[str, Any]) -> None:
    messages = row.get("messages", [])
    if [message.get("role") for message in messages] != ["system", "user", "assistant"]:
        raise ValueError(f"invalid message roles: {row.get('family_id')}")
    targets = text_parts(messages[2])
    if len(targets) != 1:
        raise ValueError(f"invalid assistant content: {row.get('family_id')}")
    lines = [line.strip() for line in targets[0]["text"].split("\n") if line.strip()]
    if not (
        len(lines) == 2
        and lines[0].lower().startswith("evidence:")
        and lines[1].lower().startswith("reference:")
    ):
        raise ValueError(f"invalid two-line target: {row.get('family_id')}")


def user_text(row: dict[str, Any]) -> str:
    return "\n".join(part.get("text", "") for part in text_parts(row["messages"][1]))


def image_count(row: dict[str, Any]) -> int:
    return sum(
        part.get("type") in {"image", "image_url"}
        for message in row.get("messages", [])
        for part in message.get("content", [])
    )


def source_id(row: dict[str, Any]) -> str:
    return row.get("source_family_id") or row["family_id"].removesuffix("::text_ground")


def prepare_visual(row: dict[str, Any]) -> dict[str, Any]:
    row = copy.deepcopy(row)
    validate_target(row)
    if image_count(row) != 5:
        raise ValueError(f"visual record does not contain five images: {row['family_id']}")
    if not user_text(row).rstrip().endswith("<ground>"):
        raise ValueError(f"visual record lacks <ground> suffix: {row['family_id']}")
    row["modality"] = "visual"
    return row


def prepare_text(row: dict[str, Any], metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    row = copy.deepcopy(row)
    validate_target(row)
    if image_count(row):
        raise ValueError(f"text record contains an image: {row['family_id']}")
    original_id = row["family_id"]
    row["family_id"] = f"{original_id}::text_ground"
    row["source_family_id"] = original_id
    row["mode"] = "ground"
    row["modality"] = "text"
    row["messages"][0]["content"] = [{"type": "text", "text": TEXT_SYSTEM}]
    parts = text_parts(row["messages"][1])
    if len(parts) != 1:
        raise ValueError(f"text record must have one user text part: {original_id}")
    if metadata is not None:
        hits = metadata["text_hits"]
        selected = list(hits[:3])
        source_document = metadata["document_id"]
        if not any(hit.get("document_id") == source_document for hit in selected):
            selected.append(next(hit for hit in hits if hit.get("document_id") == source_document))
        rendered = "\n\n".join(
            f"===== Retrieved rank {index} =====\n"
            f"document: {hit['document']}\nchunk: {hit['chunk_id']}\n{hit['text']}"
            for index, hit in enumerate(selected, 1)
        )
        prompt = f"Question: {metadata['question']}\n\nRetrieved textual chunks:\n{rendered}"
        row["compact_text_hit_count"] = len(selected)
        row["original_text_hit_count"] = len(hits)
    else:
        prompt = parts[0]["text"].rstrip()
    if not prompt.endswith("<ground>"):
        parts[0]["text"] = prompt + "\n<ground>"
    if not user_text(row).rstrip().endswith("<ground>"):
        raise ValueError(f"failed to append <ground>: {original_id}")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visual", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--text-metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    text_metadata = {}
    if args.text_metadata:
        text_metadata = {row["family_id"]: row for row in read_jsonl(args.text_metadata)}

    audit: dict[str, Any] = {
        "status": "PASS",
        "sources": {"visual": str(args.visual), "text": str(args.text)},
        "text_transformation": "append <ground>; replace system instruction; add metadata",
        "splits": {},
    }
    split_sources: dict[str, set[str]] = {}
    for split in ("train", "validation"):
        visual = [prepare_visual(row) for row in read_jsonl(args.visual / f"{split}.jsonl")]
        text = [
            prepare_text(row, text_metadata.get(row["family_id"]))
            for row in read_jsonl(args.text / f"{split}.jsonl")
        ]
        rows = visual + text
        ids = [row["family_id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate family IDs in {split}")
        split_sources[split] = {source_id(row) for row in rows}
        destination = args.output / f"{split}.jsonl"
        audit["splits"][split] = {
            "records": len(rows),
            "by_modality": dict(sorted(Counter(row["modality"] for row in rows).items())),
            "by_dataset": dict(sorted(Counter(row["dataset"] for row in rows).items())),
            "all_user_prompts_end_ground": all(
                user_text(row).rstrip().endswith("<ground>") for row in rows
            ),
            "all_targets_exact_two_lines": True,
            "top_level_reference_answer_fields": sum("reference_answer" in row for row in rows),
            "text_prompt_max_characters": max(
                (len(user_text(row)) for row in text), default=0
            ),
            "sha256": write_jsonl(destination, rows),
        }

    overlap = split_sources["train"] & split_sources["validation"]
    audit["source_family_train_validation_overlap"] = len(overlap)
    if overlap:
        audit["status"] = "FAIL"
        audit["overlap_examples"] = sorted(overlap)[:20]
        raise ValueError(f"source-family train/validation overlap: {len(overlap)}")
    (args.output / "AUDIT.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
