#!/usr/bin/env python3
"""Build independent LoRA task datasets for the modular document agent."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


PROMPTS = {
    "search": "<SEARCH> Rewrite the original question as a precise request for the evidence that must be found. Preserve every entity, scope, condition, comparison, and requested part. Do not answer the question.",
    "locate": "<LOCATE> Identify the relevant supplied image IDs and the specific table, figure, panel, or text region. Return only visible source locations; do not answer the question.",
    "ask": "<ASK> Decompose the original question into the minimum atomic reading questions required to collect all supporting facts. Do not include answers.",
    "ground": "<GROUND> Inspect the supplied document evidence and transcribe only the visible facts needed to answer the question. Preserve exact entity, row, column, panel, date, unit, condition, and comparison bindings. For a derived question, provide source facts without calculating the final answer. Return exactly two lines: evidence: [facts] and reference: [specific visible locator].",
    "solve": "<SOLVE> Answer the original question using only the supplied verified evidence notes. Perform required comparison, counting, arithmetic, or reasoning. Answer every requested part once and end with `final_answer: [answer]`.",
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def example(task: str, row: dict, trajectory: dict | None, view: str = "five_page") -> dict:
    pages = row["candidate_pages"]
    images = []
    if task == "ground" and view == "region" or task == "ask":
        wanted = set(row["relevant_page_ids"])
        pages = [page for page in pages if page["id"] in wanted]
    if task in {"locate", "ask", "ground"}:
        images = [page["path"] for page in pages]
        labels = "\n".join(f"{page['id']}: <image>" for page in pages)
    else:
        labels = ""
    assert trajectory is not None or task == "ground"
    if task == "search":
        user = f"Original question: {row['question']}"
        target = trajectory["location_question"]
    elif task == "locate":
        user = f"{labels}\nOriginal question: {row['question']}\nEvidence request: {trajectory['location_question']}"
        target = "locations:\n" + "\n".join(f"- {x['page_id']}: {x['object']}" for x in trajectory["locations"])
    elif task == "ask":
        locations = "; ".join(f"{x['page_id']}: {x['object']}" for x in trajectory["locations"])
        user = f"{labels}\nOriginal question: {row['question']}\nSelected locations: {locations}"
        target = "reading_questions:\n" + "\n".join(f"{i}. {q}" for i, q in enumerate(trajectory["reading_questions"], 1))
    elif task == "ground":
        user = f"{labels}\nQuestion: {row['question']}"
        target = row["audited_evidence"]
    else:
        user = f"Original question: {row['question']}\nVerified evidence notes:\n{row['audited_evidence']}"
        target = trajectory["solve_response"]
    result = {
        "id": f"{row['id']}::{task}::{view}",
        "messages": [
            {"role": "system", "content": PROMPTS[task]},
            {"role": "user", "content": user},
            {"role": "assistant", "content": target},
        ],
    }
    if images:
        result["images"] = images
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    info = {}
    counts = {}
    for split in ("train", "validation"):
        rows = load_jsonl(args.pilot / f"{split}.jsonl")
        trajectories = {x["id"]: x["trajectory"] for x in load_jsonl(args.teacher / f"{split}.jsonl")}
        for task in PROMPTS:
            converted = []
            for row in rows:
                if task == "ground" and split == "train":
                    converted.extend([example(task, row, None, "region"), example(task, row, None, "five_page")])
                else:
                    converted.append(example(task, row, trajectories.get(row["id"]), "five_page"))
            random.Random(82).shuffle(converted)
            filename = f"{task}_{split}.json"
            (args.output / filename).write_text(json.dumps(converted, ensure_ascii=False, indent=2) + "\n")
            name = f"b82_{task}_{split}"
            spec = {
                "file_name": filename, "formatting": "sharegpt", "columns": {"messages": "messages"},
                "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"},
            }
            if any("images" in item for item in converted):
                spec["columns"]["images"] = "images"
            info[name] = spec
            counts[name] = len(converted)
    (args.output / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")
    summary = {"status": "PASS", "counts": counts}
    (args.output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
