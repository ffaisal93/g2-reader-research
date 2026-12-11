#!/usr/bin/env python3
"""Build the selected B89 deployment routes from frozen question-only predictions."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from systems.b83_guarded_router.policy import reject_b82_output


PROJECT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
EXP = PROJECT / "experiments/b89_outcome_router"


def jsonl(path):
    return [json.loads(line) for line in path.open() if line.strip()]


def arm(path, name):
    result = {}
    for filename in path.glob("*.json"):
        row = json.loads(filename.read_text())
        if row.get("arm") == name:
            result[row["question_id"]] = row["judge"]
    return result


def records(path):
    result = {}
    for filename in path.glob("*.json"):
        row = json.loads(filename.read_text())
        result[row["id"]] = row
    return result


def summarize(route, b47, b82, subset):
    counts = Counter(records=len(subset))
    deltas = {metric: Counter() for metric in ("correct", "factually_correct", "complete")}
    for qid in subset:
        use = route[qid]
        counts["routed_b82"] += use
        chosen = b82[qid] if use else b47[qid]
        for metric in deltas:
            counts[metric] += bool(chosen[metric])
            if use:
                delta = int(bool(b82[qid][metric])) - int(bool(b47[qid][metric]))
                deltas[metric]["gain" if delta > 0 else "loss" if delta < 0 else "tie"] += 1
    return {
        "records": counts["records"], "routed_b82": counts["routed_b82"],
        "strict_correct": counts["correct"], "factually_correct": counts["factually_correct"],
        "complete": counts["complete"],
        "rates": {"strict": counts["correct"] / len(subset),
                  "factual": counts["factually_correct"] / len(subset),
                  "complete": counts["complete"] / len(subset)},
        "selected_deltas": {key: dict(value) for key, value in deltas.items()},
    }


def main():
    evaluation = jsonl(PROJECT / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/data/complete1514/diagnostic.jsonl")
    ids = [row["question_id"] for row in evaluation]
    heldout = {path.stem for path in (PROJECT / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/heldout1364/b79_visual/records").glob("*.json")}
    splits = {"full1514": set(ids), "development150": set(ids) - heldout, "heldout1364": heldout}

    # Qwen3: union of independently trained taxonomy and conservative outcome signals.
    q3_cv = {row["question_id"]: row["route"] == "b82" for row in jsonl(EXP / "results/qwen3_full1514_predictions_cv.jsonl")}
    q3_taxonomy = {row["question_id"]: bool(row["derived_specialist_eligible"])
                   for row in jsonl(PROJECT / "experiments/b88_taxonomy_router/results/qwen3/predictions.jsonl")}
    q3_records = records(PROJECT / "experiments/b82_modular_agent/evaluation/complete1514_selected/records")
    q3_route = {}
    q3_rows = []
    for row in evaluation:
        qid = row["question_id"]
        candidate = q3_cv[qid] or q3_taxonomy[qid]
        record = q3_records[qid]
        finish = record.get("generation", {}).get("solve", {}).get("finish_reason")
        valid = not reject_b82_output(record["answer"], finish)
        route = bool(candidate and valid)
        q3_route[qid] = route
        q3_rows.append({"question_id": qid, "route": "b82" if route else "b47",
                        "taxonomy_signal": q3_taxonomy[qid], "outcome_signal": q3_cv[qid],
                        "output_guard_passed": valid if candidate else None})

    # Qwen3.5: the training-selected outcome router plus output guard.
    q35_source = jsonl(EXP / "results/qwen35_full1514_predictions.jsonl")
    q35_route = {row["question_id"]: row["route"] == "b82" for row in q35_source}
    q35_rows = q35_source

    q3_b47 = arm(PROJECT / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/semantic/records", "b47")
    q3_b82 = arm(PROJECT / "experiments/b82_modular_agent/evaluation/complete1514_semantic/records", "b82")
    q35_b47 = arm(PROJECT / "training_packets/qwen35_b40_b47_optimized_20261022/evaluation/full1514_semantic/records", "q35_best")
    q35_b82 = arm(PROJECT / "experiments/b85_b82_qwen3_qwen35_comparison/evaluation/trained_qwen35_b82/judgments", "trained_qwen35_b82")

    (EXP / "results/qwen3_final_predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in q3_rows))
    (EXP / "results/qwen35_final_predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in q35_rows))
    report = {
        "input_at_route_time": "question text only",
        "qwen3": {
            "policy": "(B88 derived taxonomy signal OR B89 grouped-CV outcome signal) AND B82 output guard",
            "artifacts": {
                "taxonomy_models": str(PROJECT / "experiments/b88_taxonomy_router/results/qwen3/models"),
                "outcome_model": str(EXP / "results/qwen3_router_cv.joblib"),
            },
            "evaluation": {split: summarize(q3_route, q3_b47, q3_b82, subset) for split, subset in splits.items()},
        },
        "qwen35": {
            "policy": "B89 training-selected outcome score threshold AND B82 output guard",
            "artifacts": {"outcome_model": str(EXP / "results/qwen35_router.joblib")},
            "evaluation": {split: summarize(q35_route, q35_b47, q35_b82, subset) for split, subset in splits.items()},
        },
    }
    (EXP / "FINAL_DEPLOYMENT.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
