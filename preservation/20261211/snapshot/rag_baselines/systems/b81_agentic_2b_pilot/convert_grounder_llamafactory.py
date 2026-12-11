#!/usr/bin/env python3
"""Convert canonical B81 records to LLaMA-Factory ShareGPT multimodal data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SYSTEM = (
    "<GROUND> Inspect the supplied document evidence and transcribe only the visible facts needed "
    "to answer the question. Preserve exact entity, row, column, panel, date, unit, condition, and "
    "comparison bindings. For a derived question, provide the source facts without calculating the "
    "final answer. Return exactly two lines: evidence: [facts] and reference: [specific visible locator]."
)


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def make(row: dict, view: str) -> dict:
    pages = row["candidate_pages"]
    if view == "region":
        relevant = set(row["relevant_page_ids"])
        pages = [page for page in pages if page["id"] in relevant]
    labels = "\n".join(f"{page['id']}: <image>" for page in pages)
    user = f"{labels}\nQuestion: {row['question']}"
    return {
        "id": f"{row['id']}::{view}",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": row["audited_evidence"]},
        ],
        "images": [page["path"] for page in pages],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for split in ("train", "validation", "evaluation"):
        rows = load(args.pilot / f"{split}.jsonl")
        views = ("region", "five_page") if split == "train" else ("five_page",)
        converted = [make(row, view) for row in rows for view in views]
        name = f"ground_{split}.json"
        (args.output / name).write_text(json.dumps(converted, ensure_ascii=False, indent=2) + "\n")
        outputs[split] = len(converted)
        if split == "train":
            for view in views:
                view_rows = [make(row, view) for row in rows]
                view_name = f"ground_{view}_train.json"
                (args.output / view_name).write_text(json.dumps(view_rows, ensure_ascii=False, indent=2) + "\n")
                outputs[f"train_{view}"] = len(view_rows)
    dataset_info = {
        f"b81_ground_{split}": {
            "file_name": f"ground_{split}.json", "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"},
        }
        for split in ("train", "validation", "evaluation")
    }
    dataset_info["b81_ground_region_train"] = {
        "file_name": "ground_region_train.json", "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"},
    }
    dataset_info["b81_ground_five_page_train"] = {
        "file_name": "ground_five_page_train.json", "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"},
    }
    (args.output / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "records": outputs}, indent=2))


if __name__ == "__main__":
    main()
