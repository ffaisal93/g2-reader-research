#!/usr/bin/env python3
"""Join frozen prompt-B82 visual traces with frozen Qwen3 text evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_records(*roots: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for root in roots:
        for path in root.glob("*.json"):
            row = json.loads(path.read_text())
            if row["id"] in records:
                raise RuntimeError(f"Duplicate ID: {row['id']}")
            records[row["id"]] = row
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--b82-old", type=Path, required=True)
    parser.add_argument("--b82-new", type=Path, required=True)
    parser.add_argument("--text-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    diagnostic = [json.loads(line) for line in args.diagnostic.open() if line.strip()]
    b82 = load_records(args.b82_old, args.b82_new)
    text = load_records(args.text_records)
    ids = {row["id"] for row in diagnostic}
    if len(diagnostic) != 2271 or len(ids) != 2271 or set(b82) != ids or set(text) != ids:
        raise RuntimeError({"diagnostic": len(ids), "b82": len(b82), "text": len(text)})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for row in diagnostic:
            question_id = row["id"]
            visual = b82[question_id]
            textual = text[question_id]
            sources = [
                {
                    "rank": chunk.get("rank"),
                    "document": chunk.get("document"),
                    "chunk": chunk.get("rank_in_document"),
                }
                for chunk in textual["retrieved_chunks"]
            ]
            value = {
                "id": question_id,
                "dataset": row["dataset"],
                "question": row["question"],
                "reference_answer": row["reference_answer"],
                "direct_answer_draft": visual.get("direct_answer_draft", ""),
                "search": visual.get("search", ""),
                "visual_evidence": visual.get("evidence", ""),
                "visual_page_ids": visual.get("predicted_page_ids", []),
                "text_evidence": textual.get("textual_response", {}).get("Evidence", ""),
                "text_sources": sources,
            }
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "PASS", "records": len(diagnostic)}, indent=2))


if __name__ == "__main__":
    main()
