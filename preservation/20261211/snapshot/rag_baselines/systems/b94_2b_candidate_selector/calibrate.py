#!/usr/bin/env python3
"""Freeze selector thresholds from document-disjoint training validation records."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sklearn.metrics import balanced_accuracy_score


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--experiment", type=Path, required=True)
    ap.add_argument("--objective", choices=("accuracy", "balanced_accuracy", "switch_net"), default="accuracy")
    ap.add_argument("--false-switch-cost", type=float, default=1.5,
                    help="Penalty for routing away from the family default under switch_net.")
    args = ap.parse_args()
    report = {"status": "FROZEN_BEFORE_EVALUATION", "evaluation_used": False,
              "calibration_objective": args.objective, "families": {}}
    for family in ("qwen3", "qwen35"):
        rows = [json.loads(path.read_text()) for path in (args.experiment / "validation" / family).glob("*.json")]
        if not rows:
            raise RuntimeError(f"no validation predictions for {family}")
        default = "direct" if family == "qwen3" else "planned"
        candidates = sorted({0.0, 1.0, *[row["probability_planned"] for row in rows]})
        best = None
        for threshold in candidates:
            predicted = ["planned" if row["probability_planned"] >= threshold else "direct" for row in rows]
            truth = [row["preferred_route"] for row in rows]
            correct = sum(value == expected for value, expected in zip(predicted, truth))
            switches = sum(value != default for value in predicted)
            if args.objective == "balanced_accuracy":
                primary = balanced_accuracy_score(truth, predicted)
            elif args.objective == "switch_net":
                true_switch = sum(p != default and p == t for p, t in zip(predicted, truth))
                false_switch = sum(p != default and p != t for p, t in zip(predicted, truth))
                primary = true_switch - args.false_switch_cost * false_switch
            else:
                primary = correct / len(rows)
            score = (primary, correct, -switches)
            if best is None or score > best[0]:
                best = (score, threshold, predicted)
        score, threshold, predicted = best
        report["families"][family] = {
            "records": len(rows), "default": default, "probability_planned_threshold": threshold,
            "validation_objective_value": score[0],
            "validation_label_accuracy": score[1] / len(rows),
            "validation_switches": -score[2],
        }
        if args.objective == "switch_net":
            report["families"][family]["false_switch_cost"] = args.false_switch_cost
    raw = json.dumps(report, sort_keys=True).encode(); report["freeze_sha256"] = hashlib.sha256(raw).hexdigest()
    destination = args.experiment / "frozen" / "SELECTOR_THRESHOLDS.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
