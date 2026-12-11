#!/usr/bin/env python3
"""Summarize strict/factual/complete outcomes for B111 diagnostic variants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_judgments(path: Path) -> dict[str, dict]:
    rows = {}
    for source in path.glob("*.json"):
        row = json.loads(source.read_text()); rows[row["question_id"]] = row["judge"]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--b108", type=Path, required=True)
    parser.add_argument("--visdom", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.root / "diagnostic/MANIFEST.json").read_text())
    groups = {row["id"]: row["group"] for row in manifest}
    systems = {
        "B108": load_judgments(args.b108),
        "VisDoM-B47": load_judgments(args.visdom),
        "B111 regenerate": load_judgments(args.root / "diagnostic/judgments"),
        "B111 conservative": load_judgments(args.root / "diagnostic/conservative_judgments"),
    }
    for name, values in systems.items():
        if set(groups) - set(values):
            raise RuntimeError(f"{name}: missing {len(set(groups)-set(values))} judgments")
    output = {"groups": {}}
    for group in ("repair_target", "stable_positive", "protect_b108_win", "all"):
        ids = [qid for qid, value in groups.items() if value == group] if group != "all" else list(groups)
        output["groups"][group] = {}
        for name, values in systems.items():
            output["groups"][group][name] = {
                field: {"count": sum(bool(values[qid][field]) for qid in ids), "total": len(ids)}
                for field in ("correct", "factually_correct", "complete")
            }
    (args.root / "diagnostic/SUMMARY.json").write_text(json.dumps(output, indent=2) + "\n")
    for group, values in output["groups"].items():
        print("\n", group)
        for name, metrics in values.items():
            print(name, " ".join(f"{key}={value['count']}/{value['total']}" for key, value in metrics.items()))


if __name__ == "__main__":
    main()
