#!/usr/bin/env python3
"""Evaluate frozen B93 distilled selectors. This file never fits models or thresholds."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack

from train import numeric_features, render, taxonomy_features


def load_traces(root: Path) -> dict[str, dict]:
    out = {}
    for path in root.glob("*.json"):
        row = json.loads(path.read_text())
        out[row["id"]] = row
    return out


def load_judgments(root: Path, arm: str | None = None) -> dict[str, dict]:
    out = {}
    for path in root.glob("*.json"):
        row = json.loads(path.read_text())
        if arm is not None and row.get("arm") != arm:
            continue
        out[row["question_id"]] = row["judge"]
    return out


def candidate_row(trace: dict) -> dict:
    return {
        "question": trace["question"],
        "b47_answer": str(trace.get("direct_answer_draft", "")),
        "b82_answer": str(trace.get("answer", "")),
        "b82_output_valid": bool(str(trace.get("answer", "")).strip()),
    }


def select(artifact: dict, traces: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    rows = [candidate_row(trace) for trace in traces]
    config = artifact["config"]
    texts = [render(row, trace, config["representation"]) for row, trace in zip(rows, traces)]
    raw_numeric = np.stack([numeric_features(row, trace) for row, trace in zip(rows, traces)])
    taxonomy, _ = taxonomy_features([row["question"] for row in rows], artifact["taxonomy_models"])
    raw_numeric = np.concatenate([raw_numeric, taxonomy], axis=1)
    numeric = (raw_numeric - artifact["numeric_mean"]) / np.maximum(artifact["numeric_std"], 1e-5)
    x = hstack([
        artifact["word"].transform(texts),
        artifact["char"].transform(texts),
        numeric,
    ]).tocsr()
    probability = artifact["model"].predict_proba(x)[:, 1]
    return probability >= artifact["threshold"], probability


def metrics(ids, selected, default, default_judge, other_judge):
    other = "b82" if default == "b47" else "b47"
    result = {"records": len(ids), "route_counts": dict(Counter(selected))}
    for metric in ("correct", "factually_correct", "complete"):
        values = []
        for qid, arm in zip(ids, selected):
            judge = default_judge[qid] if arm == default else other_judge[qid]
            values.append(bool(judge[metric]))
        count = sum(values)
        result[metric] = {"count": count, "rate": count / len(values)}
    return result


def paired(ids, selected, default, default_judge, other_judge):
    other = "b82" if default == "b47" else "b47"
    result = {}
    for metric in ("correct", "factually_correct", "complete"):
        gains = losses = ties = 0
        for qid, arm in zip(ids, selected):
            baseline = bool(default_judge[qid][metric])
            chosen = baseline if arm == default else bool(other_judge[qid][metric])
            if chosen and not baseline:
                gains += 1
            elif baseline and not chosen:
                losses += 1
            else:
                ties += 1
        result[metric] = {"gains": gains, "losses": losses, "net": gains - losses, "ties": ties}
    return result


def evaluate_family(name, model_path, trace_root, default_judge_root, default_arm,
                    other_judge_root, other_arm, output):
    artifact = joblib.load(model_path)
    traces_by_id = load_traces(trace_root)
    default_judge = load_judgments(default_judge_root, default_arm)
    other_judge = load_judgments(other_judge_root, other_arm)
    ids = sorted(set(traces_by_id) & set(default_judge) & set(other_judge))
    if len(ids) != 1514:
        raise RuntimeError(f"{name}: expected 1514 aligned records, found {len(ids)}")
    traces = [traces_by_id[qid] for qid in ids]
    switch, probability = select(artifact, traces)
    default = artifact["default"]
    other = "b82" if default == "b47" else "b47"
    selected = [other if value else default for value in switch]
    default_selected = [default] * len(ids)
    other_selected = [other] * len(ids)
    oracle_selected = []
    for qid in ids:
        d = default_judge[qid]
        o = other_judge[qid]
        choose_other = any(
            bool(o[m]) and not bool(d[m])
            for m in ("correct", "factually_correct", "complete")
        )
        oracle_selected.append(other if choose_other else default)
    report = {
        "family": name,
        "model": str(model_path),
        "threshold": artifact["threshold"],
        "default": default,
        "systems": {
            "default": metrics(ids, default_selected, default, default_judge, other_judge),
            "other": metrics(ids, other_selected, default, default_judge, other_judge),
            "b93": metrics(ids, selected, default, default_judge, other_judge),
            "diagnostic_oracle_upper_bound": metrics(ids, oracle_selected, default, default_judge, other_judge),
        },
        "b93_vs_default": paired(ids, selected, default, default_judge, other_judge),
    }
    records_path = output / f"{name}_predictions.jsonl"
    with records_path.open("w") as handle:
        for qid, trace, arm, p in zip(ids, traces, selected, probability):
            handle.write(json.dumps({
                "question_id": qid,
                "dataset": trace["dataset"],
                "question": trace["question"],
                "selected_arm": arm,
                "switch_probability": float(p),
                "threshold": artifact["threshold"],
            }) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    freeze = args.frozen / "FROZEN_TRAINING_REPORT.json"
    if not freeze.is_file():
        raise RuntimeError("Frozen training report must exist before evaluation inputs are read")
    frozen_report = json.loads(freeze.read_text())
    if frozen_report.get("status") != "FROZEN_BEFORE_EVALUATION":
        raise RuntimeError("Invalid freeze status")
    args.output.mkdir(parents=True, exist_ok=True)
    project = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
    q3_semantic = project / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/semantic/records"
    reports = {}
    reports["qwen3"] = evaluate_family(
        "qwen3", args.frozen / "qwen3.joblib",
        project / "experiments/b82_modular_agent/evaluation/complete1514_selected/records",
        q3_semantic, "b47",
        project / "experiments/b82_modular_agent/evaluation/complete1514_semantic/records", "b82",
        args.output,
    )
    reports["qwen35"] = evaluate_family(
        "qwen35", args.frozen / "qwen35.joblib",
        project / "experiments/b83_qwen35_2b_live_router/evaluation/complete1514/lr5e5/b82/records",
        project / "experiments/b85_b82_qwen3_qwen35_comparison/evaluation/trained_qwen35_b82/judgments",
        "trained_qwen35_b82",
        project / "training_packets/qwen35_b40_b47_optimized_20261022/evaluation/full1514_semantic/records",
        "q35_best",
        args.output,
    )
    result = {
        "status": "EVALUATED_FROZEN_ROUTER",
        "freeze_sha256": frozen_report["freeze_sha256"],
        "evaluation_used_for_training_or_thresholds": False,
        "families": reports,
    }
    payload = json.dumps(result, indent=2) + "\n"
    (args.output / "RESULTS.json").write_text(payload)
    (args.output / "RESULTS.sha256").write_text(hashlib.sha256(payload.encode()).hexdigest() + "\n")
    print(payload)


if __name__ == "__main__":
    main()
