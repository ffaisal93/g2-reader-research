#!/usr/bin/env python3
"""Convert frozen prompt-B82 records into ordered shared-SEARCH inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    diagnostic = [json.loads(line) for line in args.diagnostic.open() if line.strip()]
    records = {}
    for root in args.records:
        for path in root.glob("*.json"):
            row = json.loads(path.read_text())
            records[row["id"]] = row
    ids = {row["id"] for row in diagnostic}
    if len(diagnostic) != 2271 or set(records) != ids:
        raise RuntimeError({"diagnostic": len(ids), "records": len(records)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for source in diagnostic:
            row = records[source["id"]]
            value = {
                "id": source["id"], "dataset": source["dataset"],
                "question": source["question"], "reference_answer": source["reference_answer"],
                "direct_answer_draft": row.get("direct_answer_draft", ""),
                "search": row.get("search", source["question"]),
                "visual_evidence": row.get("evidence", ""),
                "visual_page_ids": row.get("predicted_page_ids", []),
            }
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "PASS", "records": len(diagnostic)}))


if __name__ == "__main__":
    main()
