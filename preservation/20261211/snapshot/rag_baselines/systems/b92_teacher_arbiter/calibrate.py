#!/usr/bin/env python3
"""Freeze conservative arbiter thresholds using training-side judgments only."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def load_jsons(roots):
    out = {}
    for root in roots:
        for path in root.glob("*.json"):
            row = json.loads(path.read_text())
            out[row["id"]] = row
    return out


def counts(ids, selected, pairs, default, other):
    result = []
    for metric in ("correct", "factually_correct", "complete"):
        result.append(sum(bool(pairs[qid][arm]["judge"][metric]) for qid, arm in zip(ids, selected)))
    return tuple(result)


def calibrate(family, decisions, pairs):
    default = "b47" if family == "qwen3" else "b82"
    other = "b82" if default == "b47" else "b47"
    default_name = "direct" if default == "b47" else "planned"
    other_name = "planned" if other == "b82" else "direct"
    ids = sorted(set(decisions) & set(pairs))
    if len(ids) != 799:
        raise RuntimeError(f"{family}: expected 799 aligned training records, got {len(ids)}")
    confidence = sorted({float(decisions[qid]["arbiter"]["confidence"]) for qid in ids})
    thresholds = sorted(set([0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 1.01] + confidence))
    best = None
    for threshold in thresholds:
        selected = []
        for qid in ids:
            arbiter = decisions[qid]["arbiter"]
            switch = arbiter["choice"] == other_name and float(arbiter["confidence"]) >= threshold
            selected.append(other if switch else default)
        metric_counts = counts(ids, selected, pairs, default, other)
        score = metric_counts + (-sum(arm == other for arm in selected),)
        candidate = (score, threshold, selected)
        if best is None or candidate[0] > best[0]:
            best = candidate
    score, threshold, selected = best
    baseline = [default] * len(ids)
    return {
        "family": family, "records": len(ids), "default": default, "other": other,
        "default_choice_name": default_name, "other_choice_name": other_name,
        "threshold": threshold, "switch_count": sum(arm == other for arm in selected),
        "training_counts": dict(zip(("strict", "factual", "complete"), score[:3])),
        "training_default_counts": dict(zip(("strict", "factual", "complete"), counts(ids, baseline, pairs, default, other))),
        "raw_choice_counts": dict(Counter(decisions[qid]["arbiter"]["choice"] for qid in ids)),
        "confidence_counts": dict(Counter(str(decisions[qid]["arbiter"]["confidence"]) for qid in ids)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", type=Path, required=True)
    args = ap.parse_args()
    pair_roots = {
        "qwen3": [Path("experiments/b89_outcome_router/judgments/qwen3/records"),
                  Path("experiments/b89_outcome_router/judgments_synthetic/qwen3/records")],
        "qwen35": [Path("experiments/b89_outcome_router/judgments/qwen35/records"),
                   Path("experiments/b89_outcome_router/judgments_synthetic/qwen35/records")],
    }
    families = {}
    for family in ("qwen3", "qwen35"):
        decisions = load_jsons([args.experiment / "train" / family])
        pairs = load_jsons(pair_roots[family])
        families[family] = calibrate(family, decisions, pairs)
    report = {
        "status": "FROZEN_BEFORE_EVALUATION_SCORING",
        "evaluation_judgments_read": False,
        "selection_rule": "switch from family default only when frozen teacher selects other candidate at or above calibrated confidence",
        "families": families,
    }
    raw = json.dumps(report, sort_keys=True).encode()
    report["freeze_sha256"] = hashlib.sha256(raw).hexdigest()
    output = args.experiment / "frozen" / "THRESHOLDS.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
