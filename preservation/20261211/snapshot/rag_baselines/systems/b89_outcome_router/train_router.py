#!/usr/bin/env python3
"""Train model-specific B47/B82 routers and simulate frozen full-set outcomes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

from systems.b83_guarded_router.policy import reject_b82_output


CLASSES = np.asarray(["harm", "tie", "win"])


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def load_embedding(path: Path) -> dict[str, np.ndarray]:
    value = np.load(path)
    return {str(qid): vector for qid, vector in zip(value["ids"], value["embeddings"])}


def load_pair_dirs(paths: list[Path]) -> dict[str, dict]:
    result = {}
    for root in paths:
        for path in root.glob("*.json"):
            row = json.loads(path.read_text())
            result[row["id"]] = row
    return result


def load_arm(path: Path, arm: str) -> dict[str, dict]:
    result = {}
    # Some archived evaluation bundles place judgments directly in ``path``;
    # others add a ``records/`` level.  Read both layouts so the stable
    # question_id join is independent of the archive's directory shape.
    for filename in path.rglob("*.json"):
        row = json.loads(filename.read_text())
        if row.get("arm") == arm:
            result[row["question_id"]] = row["judge"]
    return result


def taxonomy_features(questions: list[str], model_root: Path) -> np.ndarray:
    parts = []
    for head in ("planning_structure", "answer_cardinality", "terminal_operation", "specialist_eligible"):
        model = joblib.load(model_root / f"{head}.joblib")
        parts.append(model.predict_proba(questions))
    return np.concatenate(parts, axis=1).astype(np.float32)


def label(row: dict) -> str:
    if not row.get("b82_output_valid", True):
        return "harm"
    b47, b82 = row["b47"]["judge"], row["b82"]["judge"]
    for metric in ("correct", "factually_correct"):
        delta = int(bool(b82[metric])) - int(bool(b47[metric]))
        if delta:
            return "win" if delta > 0 else "harm"
    return "tie"


def outcome(route: np.ndarray, rows: list[dict]) -> dict:
    result = Counter(records=len(rows), routed_b82=int(route.sum()))
    selected_pairs = {key: Counter() for key in ("correct", "factually_correct", "complete")}
    for use_b82, row in zip(route, rows):
        chosen = row["b82"]["judge"] if use_b82 else row["b47"]["judge"]
        for metric in selected_pairs:
            result[metric] += bool(chosen[metric])
            if use_b82:
                delta = int(bool(row["b82"]["judge"][metric])) - int(bool(row["b47"]["judge"][metric]))
                selected_pairs[metric]["gain" if delta > 0 else "loss" if delta < 0 else "tie"] += 1
    return {
        "records": result["records"], "routed_b82": result["routed_b82"],
        "strict_correct": result["correct"], "factually_correct": result["factually_correct"],
        "complete": result["complete"],
        "rates": {"strict": result["correct"] / len(rows), "factual": result["factually_correct"] / len(rows),
                  "complete": result["complete"] / len(rows)},
        "selected_deltas": {key: dict(value) for key, value in selected_pairs.items()},
    }


def select_candidate(x_train, y_train, x_val, val_rows):
    best = None
    for c in (0.03, 0.1, 0.3, 1.0, 3.0):
        for win_weight in (1.0, 1.5, 2.0, 3.0):
            for harm_weight in (1.0, 1.5, 2.0):
                weights = {"harm": harm_weight, "tie": 0.6, "win": win_weight}
                model = LogisticRegression(max_iter=4000, C=c, class_weight=weights)
                model.fit(x_train, y_train)
                probabilities = model.predict_proba(x_val)
                indices = {name: list(model.classes_).index(name) for name in model.classes_}
                p_win = probabilities[:, indices["win"]]
                p_harm = probabilities[:, indices["harm"]]
                for harm_cost in (0.5, 1.0, 1.5, 2.0, 3.0):
                    score = p_win - harm_cost * p_harm
                    candidates = np.unique(np.r_[np.linspace(-0.5, 0.7, 121), np.quantile(score, np.linspace(0, 1, 101))])
                    for threshold in candidates:
                        route = score >= threshold
                        if route.sum() < 3:
                            continue
                        metrics = outcome(route, val_rows)
                        base = outcome(np.zeros(len(route), dtype=bool), val_rows)
                        strict_gain = metrics["strict_correct"] - base["strict_correct"]
                        factual_gain = metrics["factually_correct"] - base["factually_correct"]
                        complete_gain = metrics["complete"] - base["complete"]
                        losses = metrics["selected_deltas"]["correct"].get("loss", 0)
                        key = (strict_gain, factual_gain, min(complete_gain, 0), -losses, -int(route.sum()))
                        if best is None or key > best[0]:
                            best = (key, {"C": c, "win_weight": win_weight, "harm_weight": harm_weight,
                                         "harm_cost": harm_cost, "threshold": float(threshold)}, metrics)
    if best is None:
        raise RuntimeError("no valid routing candidate")
    return best


def train_family(family: str, metadata: list[dict], pairs: dict[str, dict], embedding: dict[str, np.ndarray],
                 taxonomy_root: Path, eval_rows: list[dict], eval_b47: dict, eval_b82: dict,
                 eval_records: dict, output: Path) -> dict:
    available = [row for row in metadata if row["id"] in pairs and row["id"] in embedding]
    questions = [row["question"] for row in available]
    x = np.concatenate([np.stack([embedding[row["id"]] for row in available]),
                        taxonomy_features(questions, taxonomy_root)], axis=1)
    y = np.asarray([label(pairs[row["id"]]) for row in available])
    groups = np.asarray([row.get("document_id") or row.get("family_id") or row["id"] for row in available])
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=8901)
    train_idx, rest_idx = next(first.split(x, y, groups))
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=8902)
    val_rel, test_rel = next(second.split(x[rest_idx], y[rest_idx], groups[rest_idx]))
    val_idx, test_idx = rest_idx[val_rel], rest_idx[test_rel]
    best_key, config, val_metrics = select_candidate(x[train_idx], y[train_idx], x[val_idx], [pairs[available[i]["id"]] for i in val_idx])

    weights = {"harm": config["harm_weight"], "tie": 0.6, "win": config["win_weight"]}
    local_model = LogisticRegression(max_iter=4000, C=config["C"], class_weight=weights).fit(x[np.r_[train_idx, val_idx]], y[np.r_[train_idx, val_idx]])
    local_probability = local_model.predict_proba(x[test_idx])
    local_classes = list(local_model.classes_)
    local_score = local_probability[:, local_classes.index("win")] - config["harm_cost"] * local_probability[:, local_classes.index("harm")]
    local_rows = [pairs[available[i]["id"]] for i in test_idx]
    local_route = local_score >= config["threshold"]

    final_model = LogisticRegression(max_iter=4000, C=config["C"], class_weight=weights).fit(x, y)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, output / f"{family}_router.joblib")

    eval_ids = [row["question_id"] for row in eval_rows]
    eval_questions = [row["question"] for row in eval_rows]
    eval_x = np.concatenate([np.stack([embedding[qid] for qid in eval_ids]), taxonomy_features(eval_questions, taxonomy_root)], axis=1)
    eval_probability = final_model.predict_proba(eval_x)
    eval_classes = list(final_model.classes_)
    eval_score = eval_probability[:, eval_classes.index("win")] - config["harm_cost"] * eval_probability[:, eval_classes.index("harm")]
    raw_route = eval_score >= config["threshold"]
    full_pairs = []
    guarded_route = []
    for use_b82, row in zip(raw_route, eval_rows):
        qid = row["question_id"]
        record = eval_records[qid]
        finish = record.get("generation", {}).get("solve", {}).get("finish_reason")
        valid = not reject_b82_output(record["answer"], finish)
        guarded_route.append(bool(use_b82 and valid))
        full_pairs.append({"id": qid, "b47": {"judge": eval_b47[qid]}, "b82": {"judge": eval_b82[qid]}})
    guarded_route = np.asarray(guarded_route)
    prediction_rows = [{"question_id": qid, "question": question, "score": float(score),
                        "route": "b82" if route else "b47",
                        "p_win": float(prob[eval_classes.index("win")]),
                        "p_harm": float(prob[eval_classes.index("harm")])}
                       for qid, question, score, route, prob in zip(eval_ids, eval_questions, eval_score, guarded_route, eval_probability)]
    (output / f"{family}_full1514_predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in prediction_rows))
    return {
        "family": family, "training_records": len(available), "training_labels": dict(Counter(y)),
        "group_split": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "selected_config": config, "validation_selection_key": list(best_key),
        "validation": val_metrics,
        "heldout_training_domain": {
            "route_metrics": outcome(local_route, local_rows),
            "classification_report": classification_report(y[test_idx], local_model.predict(x[test_idx]), output_dict=True, zero_division=0),
            "confusion_matrix_labels": local_classes,
            "confusion_matrix": confusion_matrix(y[test_idx], local_model.predict(x[test_idx]), labels=local_classes).tolist(),
        },
        "full1514": {
            "b47_only": outcome(np.zeros(len(full_pairs), dtype=bool), full_pairs),
            "learned_router_raw": outcome(raw_route, full_pairs),
            "learned_router_guarded": outcome(guarded_route, full_pairs),
        },
    }


def records_from_dir(path: Path) -> dict[str, dict]:
    result = {}
    for filename in path.glob("*.json"):
        row = json.loads(filename.read_text())
        result[row["id"]] = row
    return result


def main() -> None:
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
    metadata = read_jsonl(args.seed) + read_jsonl(args.synthetic)
    embedding = load_embedding(args.embedding); eval_rows = read_jsonl(args.eval_data)
    reports = {}
    for family in ("qwen3", "qwen35"):
        reports[family] = train_family(
            family, metadata, load_pair_dirs(getattr(args, f"{family}_pairs")), embedding, args.taxonomy_models,
            eval_rows, load_arm(getattr(args, f"{family}_eval_b47"), getattr(args, f"{family}_eval_b47_arm")),
            load_arm(getattr(args, f"{family}_eval_b82"), getattr(args, f"{family}_eval_b82_arm")),
            records_from_dir(getattr(args, f"{family}_eval_records")), args.output)
    (args.output / "REPORT.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
