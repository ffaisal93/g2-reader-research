#!/usr/bin/env python3
"""Finalize the two adapter-free B83 evaluations."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from common.evaluation.score_answers import exact_match, word_f1  # noqa: E402


FIELDS = ("correct", "factually_correct", "complete")


def load(directory: Path, key: str, pattern: str = "*.json") -> dict[str, dict]:
    result = {}
    for path in directory.glob(pattern):
        row = json.loads(path.read_text())
        result[row[key]] = row
    return result


def deterministic(ids: list[str], records: dict[str, dict]) -> dict:
    em = sum(exact_match(records[q]["answer"], records[q]["reference_answer"]) for q in ids)
    return {"questions": len(ids), "exact_match_count": em, "exact_match_rate": em / len(ids),
            "mean_word_f1": sum(word_f1(records[q]["answer"], records[q]["reference_answer"])
                                for q in ids) / len(ids)}


def semantic(ids: list[str], judgments: dict[str, dict]) -> dict:
    result = {"questions": len(ids)}
    for field in FIELDS:
        count = sum(judgments[q]["judge"][field] for q in ids)
        result[field] = {"count": count, "rate": count / len(ids)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--b47-judgments", type=Path, required=True)
    parser.add_argument("--b83-judgments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = [json.loads(line) for line in args.diagnostic.open() if line.strip()]
    expected = {row["question_id"] for row in sources}
    arms = ("qwen3_vl_2b", "qwen35_2b")
    records = {arm: load(args.experiment / arm / "evaluation/complete1514/records", "id") for arm in arms}
    judgments = {arm: load(args.experiment / arm / "evaluation/semantic/records", "question_id",
                           f"{arm}__*.json") for arm in arms}
    judgments["b47"] = load(args.b47_judgments, "question_id", "b47__*.json")
    judgments["b83"] = load(args.b83_judgments, "question_id", "b83__*.json")
    for name, rows in {**records, **judgments}.items():
        if set(rows) != expected:
            raise RuntimeError(f"{name}: expected {len(expected)} IDs, found {len(rows)}")
    groups = defaultdict(list)
    for source in sources:
        groups["all"].append(source["question_id"])
        groups[source["dataset"]].append(source["question_id"])
    result = {
        "status": "PASS",
        "suite": "complete1514",
        "records": len(sources),
        "models": {
            "qwen3_vl_2b": "Qwen/Qwen3-VL-2B-Instruct",
            "qwen35_2b": "Qwen/Qwen3.5-2B",
        },
        "architecture": "B83 router with one unadapted model for every prompt-defined role",
        "adapters_used": False,
        "judge": "Qwen3.5-27B",
        "route_counts": {arm: dict(Counter(row["route_reason"] for row in records[arm].values()))
                         for arm in arms},
        "deterministic": {group: {arm: deterministic(ids, records[arm]) for arm in arms}
                          for group, ids in groups.items()},
        "semantic": {group: {arm: semantic(ids, judgments[arm])
                              for arm in ("b47", "b83", *arms)}
                     for group, ids in groups.items()},
        "paired": {},
        "audit": {
            arm: {
                "records": len(records[arm]),
                "adapters_used_true": sum(bool(row.get("adapters_used")) for row in records[arm].values()),
                "reference_used_by_generation_true": sum(bool(row.get("reference_used_by_generation"))
                                                         for row in records[arm].values()),
                "model_values": sorted({row.get("model") for row in records[arm].values()}),
            } for arm in arms
        },
    }
    comparisons = (("qwen35_2b", "qwen3_vl_2b"), ("qwen3_vl_2b", "b47"),
                   ("qwen35_2b", "b47"), ("qwen3_vl_2b", "b83"), ("qwen35_2b", "b83"))
    for left, right in comparisons:
        key = f"{left}_vs_{right}"
        result["paired"][key] = {}
        for field in FIELDS:
            gains = sum(not judgments[right][q]["judge"][field] and judgments[left][q]["judge"][field]
                        for q in expected)
            losses = sum(judgments[right][q]["judge"][field] and not judgments[left][q]["judge"][field]
                         for q in expected)
            result["paired"][key][field] = {
                "left_gains": gains, "left_losses": losses,
                "ties": len(expected) - gains - losses, "net": gains - losses,
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "route_counts": result["route_counts"],
                      "deterministic": result["deterministic"]["all"],
                      "semantic": result["semantic"]["all"], "audit": result["audit"]}, indent=2))


if __name__ == "__main__":
    main()
