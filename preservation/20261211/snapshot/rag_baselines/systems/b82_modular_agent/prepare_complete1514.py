#!/usr/bin/env python3
"""Convert the frozen complete1514 diagnostic file to B82's input schema."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.packet / "data/complete1514/diagnostic.jsonl"
    rows = []
    for line in source.open():
        row = json.loads(line)
        pages = [
            {"id": f"image_{index}", "path": str((args.packet / path).resolve())}
            for index, path in enumerate(row["image_paths"], 1)
        ]
        converted = {
            "id": row["question_id"], "dataset": row["dataset"], "question": row["question"],
            "reference_answer": row["reference_answer"], "candidate_pages": pages,
        }
        if len(pages) != 5 or not all(Path(page["path"]).is_file() for page in pages):
            raise SystemExit(f"invalid page set: {row['question_id']}")
        rows.append(converted)
    if len(rows) != 1514 or len({row["id"] for row in rows}) != 1514:
        raise SystemExit(f"expected 1514 unique records, found {len(rows)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "PASS", "records": len(rows), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
