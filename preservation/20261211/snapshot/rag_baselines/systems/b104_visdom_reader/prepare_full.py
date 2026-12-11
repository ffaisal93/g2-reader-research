#!/usr/bin/env python3
"""Materialize one absolute-path diagnostic file for all 2,271 questions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for line in args.old.open():
        row = json.loads(line)
        paths = [(args.old_root / value).resolve() for value in row["image_paths"]]
        rows.append({
            **row,
            "id": row["question_id"],
            "image_paths": [str(path) for path in paths],
            "candidate_pages": [
                {"id": f"image_{index}", "path": str(path)}
                for index, path in enumerate(paths, 1)
            ],
        })
    for line in args.new.open():
        row = json.loads(line)
        row["id"] = row.get("id", row["question_id"])
        rows.append(row)

    if len(rows) != 2271 or len({row["id"] for row in rows}) != 2271:
        raise RuntimeError(f"Expected 2,271 unique records, got {len(rows)}")
    missing = [page["path"] for row in rows for page in row["candidate_pages"] if not Path(page["path"]).is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "questions": len(rows),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "datasets": {name: sum(row["dataset"] == name for row in rows) for name in sorted({row["dataset"] for row in rows})},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
