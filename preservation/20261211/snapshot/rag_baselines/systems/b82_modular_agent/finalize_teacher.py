#!/usr/bin/env python3
"""Validate and assemble all B82 teacher shards in canonical split order."""

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    args = parser.parse_args()
    assembled = {}
    for split, expected in (("train", 300), ("validation", 50)):
        output = []
        for line in (args.pilot / f"{split}.jsonl").open():
            source = json.loads(line)
            path = args.teacher / "records" / (hashlib.sha256(source["id"].encode()).hexdigest() + ".json")
            if not path.exists():
                raise SystemExit(f"missing teacher record: {source['id']}")
            row = json.loads(path.read_text())
            if row["id"] != source["id"] or row["split"] != split:
                raise SystemExit(f"teacher identity mismatch: {source['id']}")
            output.append(row)
        if len(output) != expected:
            raise SystemExit(f"{split}: expected {expected}, found {len(output)}")
        with (args.teacher / f"{split}.jsonl").open("w") as stream:
            for row in output:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        assembled[split] = len(output)
    summary = {"status": "PASS", "records": sum(assembled.values()), **assembled, "model": "Qwen3.5-27B"}
    (args.teacher / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
