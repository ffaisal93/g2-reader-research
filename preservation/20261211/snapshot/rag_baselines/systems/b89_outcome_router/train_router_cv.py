#!/usr/bin/env python3
"""Fit a document-grouped outcome router, selecting policy on real seed questions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from systems.b83_guarded_router.policy import reject_b82_output
from systems.b89_outcome_router.train_router import (
    label, load_arm, load_embedding, load_pair_dirs, outcome, read_jsonl,
    records_from_dir, taxonomy_features,
)


def guarded_training_outcome(route: np.ndarray, rows: list[dict]) -> dict:
    route = np.asarray([bool(use and row.get("b82_output_valid", True)) for use, row in zip(route, rows)])
    return outcome(route, rows)


def select_oof(x, y, groups, is_seed, rows):
    seed_indices = np.flatnonzero(is_seed)
    folds = list(GroupKFold(n_splits=5).split(seed_indices, y[seed_indices], groups[seed_indices]))
    best = None
    for c in (0.1, 0.3, 1.0):
        for win_weight in (1.0, 2.0, 3.0):
            for harm_weight in (1.5, 2.0, 3.0):
                for synthetic_weight in (0.25, 0.5):
                    oof = np.zeros((len(seed_indices), 3), dtype=np.float32)
                    classes = None
                    fold_positions = []
                    for train_rel, test_rel in folds:
                        heldout_groups = set(groups[seed_indices[test_rel]])
                        train_idx = np.asarray([i for i, group in enumerate(groups) if group not in heldout_groups])
                        test_idx = seed_indices[test_rel]
                        weights = np.where(is_seed[train_idx], 1.0, synthetic_weight)
                        model = LogisticRegression(
                            max_iter=4000, C=c,
                            class_weight={"harm": harm_weight, "tie": 0.6, "win": win_weight},
                        ).fit(x[train_idx], y[train_idx], sample_weight=weights)
                        classes = list(model.classes_)
                        oof[test_rel] = model.predict_proba(x[test_idx])
                        fold_positions.append(test_rel)
                    p_win = oof[:, classes.index("win")]
                    p_harm = oof[:, classes.index("harm")]
                    for harm_cost in (1.0, 1.5, 2.0, 3.0):
                        score = p_win - harm_cost * p_harm
                        thresholds = np.unique(np.r_[np.linspace(-0.1, 0.7, 81), np.quantile(score, np.linspace(0, 1, 101))])
                        seed_rows = [rows[i] for i in seed_indices]
                        base = guarded_training_outcome(np.zeros(len(seed_indices), dtype=bool), seed_rows)
                        for threshold in thresholds:
                            route = score >= threshold
                            if route.sum() < 10:
                                continue
                            metrics = guarded_training_outcome(route, seed_rows)
                            fold_gains = []
                            for positions in fold_positions:
                                fold_rows = [seed_rows[i] for i in positions]
                                selected = guarded_training_outcome(route[positions], fold_rows)
                                direct = guarded_training_outcome(np.zeros(len(positions), dtype=bool), fold_rows)
                                fold_gains.append(selected["strict_correct"] - direct["strict_correct"])
                            strict_gain = metrics["strict_correct"] - base["strict_correct"]
                            factual_gain = metrics["factually_correct"] - base["factually_correct"]
                            complete_gain = metrics["complete"] - base["complete"]
                            losses = metrics["selected_deltas"]["correct"].get("loss", 0)
                            robust = min(fold_gains) >= 0
                            key = (robust, strict_gain, min(fold_gains), factual_gain,
                                   min(complete_gain, 0), -losses, -int(route.sum()))
                            if best is None or key > best[0]:
                                best = (key, {
                                    "C": c, "win_weight": win_weight, "harm_weight": harm_weight,
                                    "synthetic_weight": synthetic_weight, "harm_cost": harm_cost,
                                    "threshold": float(threshold),
                                }, metrics, fold_gains)
    if best is None:
        raise RuntimeError("no cross-validated routing candidate")
    return best


def train_family(family, seed, synthetic, pairs, embedding, taxonomy_root,
                 eval_rows, eval_b47, eval_b82, eval_records, output):
    metadata = seed + synthetic
    available = [row for row in metadata if row["id"] in pairs and row["id"] in embedding]
    questions = [row["question"] for row in available]
    x = np.concatenate([
        np.stack([embedding[row["id"]] for row in available]),
        taxonomy_features(questions, taxonomy_root),
    ], axis=1)
    y = np.asarray([label(pairs[row["id"]]) for row in available])
    groups = np.asarray([row.get("document_id") or row.get("family_id") or row["id"] for row in available])
    is_seed = np.asarray([row.get("source") == "sft_1000_v2_unused_question" for row in available])
    best_key, config, oof_metrics, fold_gains = select_oof(
        x, y, groups, is_seed, [pairs[row["id"]] for row in available])
    sample_weight = np.where(is_seed, 1.0, config["synthetic_weight"])
    model = LogisticRegression(
        max_iter=4000, C=config["C"],
        class_weight={"harm": config["harm_weight"], "tie": 0.6, "win": config["win_weight"]},
    ).fit(x, y, sample_weight=sample_weight)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / f"{family}_router_cv.joblib")

    eval_ids = [row["question_id"] for row in eval_rows]
    eval_questions = [row["question"] for row in eval_rows]
    eval_x = np.concatenate([
        np.stack([embedding[qid] for qid in eval_ids]),
        taxonomy_features(eval_questions, taxonomy_root),
    ], axis=1)
    probability = model.predict_proba(eval_x)
    classes = list(model.classes_)
    score = probability[:, classes.index("win")] - config["harm_cost"] * probability[:, classes.index("harm")]
    raw_route = score >= config["threshold"]
    guarded_route, full_pairs, predictions = [], [], []
    for qid, question, raw, value, prob in zip(eval_ids, eval_questions, raw_route, score, probability):
        record = eval_records[qid]
        finish = record.get("generation", {}).get("solve", {}).get("finish_reason")
        route = bool(raw and not reject_b82_output(record["answer"], finish))
        guarded_route.append(route)
        full_pairs.append({"id": qid, "b47": {"judge": eval_b47[qid]}, "b82": {"judge": eval_b82[qid]}})
        predictions.append({"question_id": qid, "question": question, "score": float(value),
                            "route": "b82" if route else "b47",
                            "p_win": float(prob[classes.index("win")]),
                            "p_harm": float(prob[classes.index("harm")])})
    guarded_route = np.asarray(guarded_route)
    (output / f"{family}_full1514_predictions_cv.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in predictions))
    return {
        "family": family,
        "training_records": len(available),
        "real_seed_records": int(is_seed.sum()),
        "synthetic_records": int((~is_seed).sum()),
        "training_labels": dict(Counter(y)),
        "selected_config": config,
        "selection_key": list(best_key),
        "real_seed_oof_fold_strict_gains": fold_gains,
        "real_seed_oof": oof_metrics,
        "full1514": {
            "b47_only": outcome(np.zeros(len(full_pairs), dtype=bool), full_pairs),
            "learned_router_raw": outcome(raw_route, full_pairs),
            "learned_router_guarded": outcome(guarded_route, full_pairs),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=Path, required=True); ap.add_argument("--synthetic", type=Path, required=True)
    ap.add_argument("--embedding", type=Path, required=True); ap.add_argument("--taxonomy-models", type=Path, required=True)
    ap.add_argument("--eval-data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    for family in ("qwen3", "qwen35"):
        ap.add_argument(f"--{family}-pairs", type=Path, action="append", required=True)
        ap.add_argument(f"--{family}-eval-b47", type=Path, required=True); ap.add_argument(f"--{family}-eval-b47-arm", required=True)
        ap.add_argument(f"--{family}-eval-b82", type=Path, required=True); ap.add_argument(f"--{family}-eval-b82-arm", required=True)
        ap.add_argument(f"--{family}-eval-records", type=Path, required=True)
    args = ap.parse_args()
    seed, synthetic = read_jsonl(args.seed), read_jsonl(args.synthetic)
    embedding, eval_rows = load_embedding(args.embedding), read_jsonl(args.eval_data)
    reports = {}
    for family in ("qwen3", "qwen35"):
        reports[family] = train_family(
            family, seed, synthetic, load_pair_dirs(getattr(args, f"{family}_pairs")), embedding,
            args.taxonomy_models, eval_rows,
            load_arm(getattr(args, f"{family}_eval_b47"), getattr(args, f"{family}_eval_b47_arm")),
            load_arm(getattr(args, f"{family}_eval_b82"), getattr(args, f"{family}_eval_b82_arm")),
            records_from_dir(getattr(args, f"{family}_eval_records")), args.output)
    (args.output / "REPORT_CV.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
