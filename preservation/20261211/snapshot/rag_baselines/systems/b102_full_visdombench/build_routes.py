#!/usr/bin/env python3
"""Materialize base, B47, and frozen B98 outputs from B82 traces."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def load_dir(path: Path) -> dict:
    rows = {}
    for source in path.glob("*.json"):
        row = json.loads(source.read_text())
        rows[row["id"]] = row
    return rows


def write_records(root: Path, name: str, rows: dict) -> None:
    destination = root / name / "records"
    destination.mkdir(parents=True, exist_ok=True)

    def write_one(item):
        identifier, row = item
        (destination / f"{identifier}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2) + "\n"
        )

    with ThreadPoolExecutor(max_workers=64) as pool:
        list(pool.map(write_one, rows.items()))


def answer_record(trace: dict, answer: str, arm: str) -> dict:
    return {
        "id": trace["id"],
        "dataset": trace["dataset"],
        "question": trace["question"],
        "reference_answer": trace["reference_answer"],
        "answer": answer,
        "selected_arm": arm,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("q3", "q35"), required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prompt = load_dir(args.prompt)
    trained = load_dir(args.trained)
    selector = load_dir(args.selector)
    identifiers = set(prompt) & set(trained) & set(selector)
    if not identifiers or len(identifiers) != len(prompt) or identifiers != set(trained) or identifiers != set(selector):
        raise RuntimeError(
            {"aligned": len(identifiers), "prompt": len(prompt), "trained": len(trained), "selector": len(selector)}
        )
    threshold = 0.9416541626630937 if args.family == "q3" else 0.007011796960461977
    outputs = {
        f"{args.family}_base": {},
        f"{args.family}_b47": {},
        f"{args.family}_b98": {},
    }
    b82_routes = 0
    for identifier in identifiers:
        base_trace = prompt[identifier]
        trace = trained[identifier]
        direct = trace["direct_answer_draft"]
        outputs[f"{args.family}_base"][identifier] = answer_record(
            base_trace, base_trace["direct_answer_draft"], "base"
        )
        outputs[f"{args.family}_b47"][identifier] = answer_record(trace, direct, "b47")
        use_b82 = float(selector[identifier]["probability_planned"]) >= threshold
        b82_routes += int(use_b82)
        outputs[f"{args.family}_b98"][identifier] = answer_record(
            trace, trace["answer"] if use_b82 else direct, "b82" if use_b82 else "b47"
        )
    for name, rows in outputs.items():
        write_records(args.output, name, rows)
    report = {
        "status": "PASS",
        "family": args.family,
        "records": len(identifiers),
        "threshold": threshold,
        "b82_routes": b82_routes,
        "b47_routes": len(identifiers) - b82_routes,
    }
    (args.output / f"{args.family}_ROUTES.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
