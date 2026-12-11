#!/usr/bin/env python3
"""Build a fixed 100-case B111 repair/preservation diagnostic panel."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path


def records(directory: Path, key: str) -> dict[str, Path]:
    result = {}
    for path in directory.glob("*.json"):
        row = json.loads(path.read_text())
        result[row[key]] = path
    return result


def judgments(directory: Path) -> dict[str, dict]:
    result = {}
    for path in directory.glob("*.json"):
        row = json.loads(path.read_text())
        result[row["question_id"]] = row["judge"]
    return result


def stratified_take(ids: list[str], metadata: dict[str, dict], count: int) -> list[str]:
    groups: dict[str, list[str]] = defaultdict(list)
    for qid in sorted(ids):
        groups[metadata[qid]["dataset"]].append(qid)
    chosen = []
    while len(chosen) < count and any(groups.values()):
        for dataset in sorted(groups):
            if groups[dataset] and len(chosen) < count:
                chosen.append(groups[dataset].pop(0))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b111-records", type=Path, required=True)
    parser.add_argument("--b108-judgments", type=Path, required=True)
    parser.add_argument("--visdom-judgments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    available = records(args.b111_records, "id")
    b108 = judgments(args.b108_judgments)
    visdom = judgments(args.visdom_judgments)
    metadata = {qid: json.loads(path.read_text()) for qid, path in available.items()}
    common = set(available) & set(b108) & set(visdom)
    repair = [q for q in common if not b108[q]["correct"] and visdom[q]["correct"]]
    stable = [q for q in common if b108[q]["correct"] and visdom[q]["correct"]]
    protect = [q for q in common if b108[q]["correct"] and not visdom[q]["correct"]]
    selected = (
        [(q, "repair_target") for q in stratified_take(repair, metadata, 50)]
        + [(q, "stable_positive") for q in stratified_take(stable, metadata, 25)]
        + [(q, "protect_b108_win") for q in stratified_take(protect, metadata, 25)]
    )
    if len(selected) != 100:
        raise RuntimeError({"repair": len(repair), "stable": len(stable), "protect": len(protect)})
    rec = args.output / "records"
    if rec.exists():
        shutil.rmtree(rec)
    rec.mkdir(parents=True)
    manifest = []
    for qid, group in selected:
        source = available[qid]
        (rec / source.name).symlink_to(source.resolve())
        manifest.append({"id": qid, "group": group, "dataset": metadata[qid]["dataset"]})
    (args.output / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"selected": len(selected), "groups": {g: sum(x["group"] == g for x in manifest) for g in {x["group"] for x in manifest}}}, indent=2))


if __name__ == "__main__":
    main()
