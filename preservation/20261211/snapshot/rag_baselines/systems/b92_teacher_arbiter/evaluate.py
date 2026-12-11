#!/usr/bin/env python3
"""Score frozen B92 decisions against existing independent evaluation judgments."""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path


def load_decisions(root):
    out = {}
    for path in root.glob("*.json"):
        row = json.loads(path.read_text()); out[row["id"]] = row
    return out


def load_judgments(root, arm):
    out = {}
    for filename in glob.glob(str(root / "*.json")):
        row = json.loads(Path(filename).read_text())
        if row.get("arm") == arm:
            out[row["question_id"]] = row["judge"]
    return out


def summarize(ids, selected, default, default_judge, other_judge):
    result = {"records": len(ids), "route_counts": dict(Counter(selected))}
    for metric in ("correct", "factually_correct", "complete"):
        values = [bool((default_judge if arm == default else other_judge)[qid][metric])
                  for qid, arm in zip(ids, selected)]
        result[metric] = {"count": sum(values), "rate": sum(values) / len(values)}
    return result


def one(family, config, decisions):
    default, other = config["default"], config["other"]
    default_judge = load_judgments(config["default_judgments"], config["default_arm"])
    other_judge = load_judgments(config["other_judgments"], config["other_arm"])
    ids = sorted(set(decisions) & set(default_judge) & set(other_judge))
    if len(ids) != 1514:
        raise RuntimeError(f"{family}: expected 1514 records, got {len(ids)}")
    selected = []
    for qid in ids:
        arbiter = decisions[qid]["arbiter"]
        switch = (arbiter["choice"] == config["other_choice_name"] and
                  float(arbiter["confidence"]) >= config["threshold"])
        selected.append(other if switch else default)
    default_selected = [default] * len(ids)
    other_selected = [other] * len(ids)
    paired = {}
    for metric in ("correct", "factually_correct", "complete"):
        gains = losses = 0
        for qid, arm in zip(ids, selected):
            base = bool(default_judge[qid][metric])
            value = base if arm == default else bool(other_judge[qid][metric])
            gains += int(value and not base); losses += int(base and not value)
        paired[metric] = {"gains": gains, "losses": losses, "net": gains - losses}
    return {
        "threshold": config["threshold"],
        "systems": {
            "default": summarize(ids, default_selected, default, default_judge, other_judge),
            "other": summarize(ids, other_selected, default, default_judge, other_judge),
            "b92_teacher_arbiter": summarize(ids, selected, default, default_judge, other_judge),
        },
        "b92_vs_default": paired,
    }


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--experiment", type=Path, required=True)
    args = ap.parse_args()
    frozen_path = args.experiment / "frozen" / "THRESHOLDS.json"
    frozen = json.loads(frozen_path.read_text())
    project = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
    q3_sem = project / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/semantic/records"
    configs = {
        "qwen3": {
            **frozen["families"]["qwen3"],
            "default_judgments": q3_sem, "default_arm": "b47",
            "other_judgments": project / "experiments/b82_modular_agent/evaluation/complete1514_semantic/records",
            "other_arm": "b82",
        },
        "qwen35": {
            **frozen["families"]["qwen35"],
            "default_judgments": project / "experiments/b85_b82_qwen3_qwen35_comparison/evaluation/trained_qwen35_b82/judgments",
            "default_arm": "trained_qwen35_b82",
            "other_judgments": project / "training_packets/qwen35_b40_b47_optimized_20261022/evaluation/full1514_semantic/records",
            "other_arm": "q35_best",
        },
    }
    result = {
        "status": "PASS",
        "freeze_sha256": frozen["freeze_sha256"],
        "evaluation_used_for_calibration": False,
        "families": {},
    }
    for family in ("qwen3", "qwen35"):
        decisions = load_decisions(args.experiment / "eval" / family)
        result["families"][family] = one(family, configs[family], decisions)
    output = args.experiment / "evaluation" / "RESULTS.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
