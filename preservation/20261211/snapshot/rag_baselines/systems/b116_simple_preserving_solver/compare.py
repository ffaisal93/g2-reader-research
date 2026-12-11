#!/usr/bin/env python3
"""Compare B116 with the frozen base and prompt-B82 judgments on its panel."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def load(paths):
    result = {}
    for path in paths:
        for source in path.glob("*.json"):
            row = json.loads(source.read_text())
            result[row["question_id"]] = row["judge"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base", type=Path, nargs="+", required=True)
    parser.add_argument("--prompt", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    systems = {"base": load(args.base), "prompt_b82": load(args.prompt),
               "b116": load(args.candidate)}
    metrics = ["correct", "factually_correct", "complete"]
    output = {}
    for scope in ["all", "protect_base", "adopt_planning", "both_correct", "neither_correct"]:
        ids = [row["id"] for row in manifest if scope == "all" or row["group"] == scope]
        output[scope] = {"n": len(ids)}
        for name, values in systems.items():
            output[scope][name] = {}
            for metric in metrics:
                count = sum(bool(values[qid][metric]) for qid in ids)
                output[scope][name][metric] = {"count": count, "percent": round(100*count/len(ids), 2)}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
