#!/usr/bin/env python3
"""Build and score frozen B83 by routing between already judged B47 and B82 outputs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from common.evaluation.score_answers import exact_match, word_f1  # noqa: E402
from systems.b83_guarded_router.policy import reject_b82_output, route_to_b82  # noqa: E402


FIELDS = ("correct", "factually_correct", "complete")


def load(directory: Path, key: str, pattern: str = "*.json") -> dict[str, dict]:
    rows = {}
    for path in directory.glob(pattern):
        row = json.loads(path.read_text())
        rows[row[key]] = row
    return rows


def deterministic(rows: list[dict]) -> dict:
    count = len(rows)
    em = sum(exact_match(row["answer"], row["reference_answer"]) for row in rows)
    return {
        "questions": count,
        "exact_match_count": em,
        "exact_match_rate": em / count,
        "mean_word_f1": sum(word_f1(row["answer"], row["reference_answer"]) for row in rows) / count,
    }


def semantic(ids: list[str], judgments: dict[str, dict]) -> dict:
    result = {"records": len(ids)}
    for field in FIELDS:
        count = sum(judgments[qid]["judge"][field] for qid in ids)
        result[field] = {"count": count, "rate": count / len(ids)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--b47-records", type=Path, required=True)
    parser.add_argument("--b82-records", type=Path, required=True)
    parser.add_argument("--b47-judgments", type=Path, required=True)
    parser.add_argument("--b82-judgments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sources = [json.loads(line) for line in args.diagnostic.open() if line.strip()]
    b47 = load(args.b47_records, "question_id")
    b82 = load(args.b82_records, "id")
    judge47 = load(args.b47_judgments, "question_id", "b47__*.json")
    judge82 = load(args.b82_judgments, "question_id", "b82__*.json")
    expected = {row["question_id"] for row in sources}
    for name, values in (("b47", b47), ("b82", b82), ("judge47", judge47), ("judge82", judge82)):
        if set(values) != expected:
            raise RuntimeError(f"{name}: expected {len(expected)} IDs, got {len(values)}")

    records_dir = args.output / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    combined = []
    selected_judgments = {}
    route_counts = defaultdict(int)
    for source in sources:
        qid = source["question_id"]
        candidate = b82[qid]
        routed = route_to_b82(source["question"])
        rejection = reject_b82_output(
            candidate["answer"], candidate["generation"]["solve"].get("finish_reason")) if routed else []
        use_b82 = routed and not rejection
        chosen = candidate if use_b82 else b47[qid]
        judgment = judge82[qid] if use_b82 else judge47[qid]
        reason = "b82_calculation" if use_b82 else (
            "b47_invalid_b82" if routed else "b47_default")
        route_counts[reason] += 1
        row = {
            "id": qid,
            "dataset": source["dataset"],
            "question": source["question"],
            "reference_answer": source["reference_answer"],
            "answer": chosen["answer"],
            "selected_arm": "b82" if use_b82 else "b47",
            "route_reason": reason,
            "b82_rejection_reasons": rejection,
            "reference_used_by_generation": False,
        }
        (records_dir / f"{qid}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
        combined.append(row)
        selected_judgments[qid] = judgment

    groups = defaultdict(list)
    for row in combined:
        groups["all"].append(row)
        groups[row["dataset"]].append(row)
    semantic_groups = {}
    paired_groups = {}
    for group, rows in groups.items():
        ids = [row["id"] for row in rows]
        semantic_groups[group] = {
            "b47": semantic(ids, judge47),
            "b83": semantic(ids, selected_judgments),
        }
        paired_groups[group] = {}
        for field in FIELDS:
            gain = sum(not judge47[q]["judge"][field] and selected_judgments[q]["judge"][field] for q in ids)
            loss = sum(judge47[q]["judge"][field] and not selected_judgments[q]["judge"][field] for q in ids)
            paired_groups[group][field] = {
                "b83_gains": gain, "b83_losses": loss,
                "ties": len(ids) - gain - loss, "net": gain - loss,
            }
    result = {
        "status": "PASS_B83_EXCEEDS_B47" if semantic_groups["all"]["b83"]["correct"]["count"]
        > semantic_groups["all"]["b47"]["correct"]["count"] else "FAIL",
        "suite": "complete1514",
        "records": len(combined),
        "policy": "B47 default; B82 for explicit calculation/comparison; reject malformed B82 solve output",
        "route_counts": dict(route_counts),
        "deterministic": {group: deterministic(rows) for group, rows in groups.items()},
        "semantic": semantic_groups,
        "paired": paired_groups,
        "evaluation_note": "Frozen candidate reuse; each selected answer retains its original Qwen3.5-27B judgment.",
    }
    (args.output / "SUMMARY.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
