#!/usr/bin/env python3
"""Report deterministic coverage and output-format metrics for a grounder run."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


PATTERN = re.compile(r"^evidence:\s*\S.+\nreference:\s*\S.+$", re.IGNORECASE | re.DOTALL)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    rows = [json.loads(path.read_text()) for path in sorted((args.output / "records").glob("*.json"))]
    formats = [bool(PATTERN.fullmatch(row["prediction"].strip())) for row in rows]
    datasets = Counter(row["dataset"] for row in rows)
    summary = {
        "status": "PASS" if len(rows) == args.expected else "FAIL",
        "records": len(rows), "expected": args.expected,
        "format_pass": sum(formats), "format_rate": sum(formats) / len(rows) if rows else 0,
        "datasets": dict(sorted(datasets.items())),
    }
    (args.output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
