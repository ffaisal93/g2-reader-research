#!/usr/bin/env python3
"""Score frozen B94 selector decisions using pre-existing independent judgments."""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path


def judgments(root: Path, arm: str):
    result = {}
    for name in glob.glob(str(root / "*.json")):
        row = json.loads(Path(name).read_text())
        if row.get("arm") == arm:
            result[row["question_id"]] = row["judge"]
    return result


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--experiment", type=Path, required=True); args = ap.parse_args()
    frozen = json.loads((args.experiment / "frozen" / "SELECTOR_THRESHOLDS.json").read_text())
    project = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
    configs = {
        "qwen3": (project / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/semantic/records", "b47",
                  project / "experiments/b82_modular_agent/evaluation/complete1514_semantic/records", "b82"),
        "qwen35": (project / "training_packets/qwen35_b40_b47_optimized_20261022/evaluation/full1514_semantic/records", "q35_best",
                   project / "experiments/b85_b82_qwen3_qwen35_comparison/evaluation/trained_qwen35_b82/judgments", "trained_qwen35_b82"),
    }
    result = {"status": "EVALUATED_FROZEN_SELECTOR", "evaluation_used_for_training": False,
              "freeze_sha256": frozen["freeze_sha256"], "families": {}}
    for family, (direct_root, direct_arm, planned_root, planned_arm) in configs.items():
        direct, planned = judgments(direct_root, direct_arm), judgments(planned_root, planned_arm)
        predictions = {json.loads(path.read_text())["id"]: json.loads(path.read_text())
                       for path in (args.experiment / "evaluation" / family).glob("*.json")}
        ids = sorted(set(direct) & set(planned) & set(predictions))
        if len(ids) != 1514:
            raise RuntimeError(f"{family}: expected 1514 records, got {len(ids)}")
        threshold = frozen["families"][family]["probability_planned_threshold"]
        routes = ["planned" if predictions[qid]["probability_planned"] >= threshold else "direct" for qid in ids]
        metrics = {}
        for metric in ("correct", "factually_correct", "complete"):
            values = [bool((planned if route == "planned" else direct)[qid][metric]) for qid, route in zip(ids, routes)]
            metrics[metric] = {"count": sum(values), "rate": sum(values) / len(values)}
        result["families"][family] = {"records": len(ids), "threshold": threshold,
                                      "route_counts": dict(Counter(routes)), **metrics}
    destination = args.experiment / "evaluation" / "RESULTS.json"
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
