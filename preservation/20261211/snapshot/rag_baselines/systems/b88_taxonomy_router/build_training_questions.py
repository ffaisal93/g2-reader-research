#!/usr/bin/env python3
"""Build a deduplicated, question-only router-training corpus from B39/B40/B47."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


def text_parts(message: dict) -> list[str]:
    content = message.get("content", [])
    if isinstance(content, str):
        return [content]
    return [str(x.get("text", "")) for x in content if x.get("type") == "text"]


def extract(row: dict) -> tuple[str, str]:
    user = next(m for m in row["messages"] if m["role"] == "user")
    assistant = next(m for m in reversed(row["messages"]) if m["role"] == "assistant")
    joined = "\n".join(text_parts(user))
    matches = re.findall(r"(?:^|\n)Question:\s*(.+?)(?=\n(?:Page \d+:|Question:)|\Z)", joined, re.S)
    if not matches:
        raise ValueError(f"question missing for {row.get('family_id')}")
    return matches[-1].strip(), "\n".join(text_parts(assistant)).strip()


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    grouped: dict[str, list[dict]] = defaultdict(list)
    for stage in ("b39", "b40", "b47"):
        source = args.packet / "data" / stage / "train.jsonl"
        for line_number, line in enumerate(source.open(), 1):
            row = json.loads(line)
            question, answer = extract(row)
            grouped[normalize(question)].append({
                "stage": stage,
                "line_number": line_number,
                "family_id": row.get("family_id"),
                "dataset": row.get("dataset"),
                "question": question,
                "reference_answer": answer,
            })

    eval_rows = [json.loads(x) for x in args.eval.open() if x.strip()]
    eval_keys = {normalize(x["question"]) for x in eval_rows}
    overlap = set(grouped) & eval_keys
    if overlap:
        raise SystemExit(f"exact normalized train/eval leakage: {len(overlap)}")

    priority = {"b47": 0, "b40": 1, "b39": 2}
    rows = []
    for key, sources in grouped.items():
        chosen = sorted(sources, key=lambda x: (priority[x["stage"]], x["line_number"]))[0]
        qid = "train_" + hashlib.sha256(key.encode()).hexdigest()[:24]
        rows.append({
            "question_id": qid,
            "question": chosen["question"],
            "reference_answer": chosen["reference_answer"],
            "dataset": chosen["dataset"],
            "family_id": chosen["family_id"],
            "source_stages": sorted({x["stage"] for x in sources}),
            "source_occurrences": len(sources),
            "source_family_ids": sorted({str(x["family_id"]) for x in sources}),
        })
    rows.sort(key=lambda x: x["question_id"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({
        "records": len(rows), "eval_records": len(eval_rows),
        "exact_normalized_overlap": len(overlap),
        "datasets": {d: sum(x["dataset"] == d for x in rows) for d in sorted({x["dataset"] for x in rows})},
    }, indent=2))


if __name__ == "__main__":
    main()
