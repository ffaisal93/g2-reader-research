#!/usr/bin/env python3
"""Build B47-versus-prompt-B82 selector traces without evaluation labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    rows = {}
    for source in path.glob("*.json"):
        row = json.loads(source.read_text())
        rows[row.get("id", row.get("question_id"))] = row
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=Path, action="append", required=True)
    parser.add_argument("--b47", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.prompt) != len(args.b47):
        raise RuntimeError("Each prompt directory needs one B47 directory")
    args.output.mkdir(parents=True, exist_ok=True)
    total = 0
    for prompt_path, b47_path in zip(args.prompt, args.b47):
        prompt, b47 = load(prompt_path), load(b47_path)
        if set(prompt) != set(b47):
            raise RuntimeError({"prompt": len(prompt), "b47": len(b47), "aligned": len(set(prompt) & set(b47))})
        for identifier, row in prompt.items():
            hybrid = dict(row)
            hybrid["direct_answer_draft"] = b47[identifier]["answer"]
            hybrid["selector_candidate_a"] = "B47"
            hybrid["selector_candidate_b"] = "prompt_only_B82"
            destination = args.output / f"{identifier}.json"
            destination.write_text(json.dumps(hybrid, ensure_ascii=False, indent=2) + "\n")
            total += 1
    if total != 2271:
        raise RuntimeError(f"Expected 2271 traces, wrote {total}")
    print(json.dumps({"status": "PASS", "records": total}))


if __name__ == "__main__":
    main()
