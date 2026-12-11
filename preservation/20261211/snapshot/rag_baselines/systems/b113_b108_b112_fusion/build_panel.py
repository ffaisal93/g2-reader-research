#!/usr/bin/env python3
"""Build a stratified B108/B112 fusion diagnostic panel."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load(path: Path, key: str) -> dict:
    values = {}
    for source in path.glob("*.json"):
        row = json.loads(source.read_text()); values[row[key]] = row
    return values


def record_paths(path: Path) -> dict[str, Path]:
    values = {}
    for source in path.glob("*.json"):
        values[json.loads(source.read_text())["id"]] = source
    return values


def take(ids: list[str], metadata: dict, n: int) -> list[str]:
    groups = defaultdict(list)
    for qid in sorted(ids): groups[metadata[qid]["dataset"]].append(qid)
    result = []
    while len(result) < n and any(groups.values()):
        for dataset in sorted(groups):
            if groups[dataset] and len(result) < n: result.append(groups[dataset].pop(0))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b112-records", type=Path, required=True)
    parser.add_argument("--b112-judgments", type=Path, required=True)
    parser.add_argument("--b108-records", type=Path, required=True)
    parser.add_argument("--b108-judgments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path)
    args = parser.parse_args()
    paths = record_paths(args.b112_records)
    records = {qid: json.loads(path.read_text()) for qid, path in paths.items()}; meta = records
    j112 = load(args.b112_judgments, "question_id"); j108 = load(args.b108_judgments, "question_id")
    groups = {
        "protect_b108": [q for q in records if j108[q]["judge"]["correct"] and not j112[q]["judge"]["correct"]],
        "adopt_b112": [q for q in records if j112[q]["judge"]["correct"] and not j108[q]["judge"]["correct"]],
        "both_correct": [q for q in records if j112[q]["judge"]["correct"] and j108[q]["judge"]["correct"]],
        "neither_correct": [q for q in records if not j112[q]["judge"]["correct"] and not j108[q]["judge"]["correct"]],
    }
    sizes = {"protect_b108": 50, "adopt_b112": 50, "both_correct": 25, "neither_correct": 25}
    args.output.mkdir(parents=True, exist_ok=True); panel = args.output / "b112_records"; panel.mkdir(exist_ok=True)
    manifest = []
    for group, ids in groups.items():
        for qid in take(ids, meta, sizes[group]):
            path = paths[qid]
            destination = panel / path.name
            if not destination.exists(): destination.symlink_to(path.resolve())
            manifest.append({"id": qid, "dataset": meta[qid]["dataset"], "group": group})
    (args.output / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.diagnostic:
        selected = {row["id"] for row in manifest}
        with args.diagnostic.open() as source, (args.output / "diagnostic.jsonl").open("w") as destination:
            for line in source:
                row = json.loads(line)
                if row["question_id"] in selected:
                    destination.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({group: sum(row["group"] == group for row in manifest) for group in sizes}, indent=2))


if __name__ == "__main__": main()
