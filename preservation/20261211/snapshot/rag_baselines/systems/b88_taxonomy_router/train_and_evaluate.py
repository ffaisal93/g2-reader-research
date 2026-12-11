#!/usr/bin/env python3
"""Train the question-only router and evaluate taxonomy and frozen B47/B82 routing."""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

from systems.b83_guarded_router.policy import reject_b82_output


HEADS = {
    "planning_structure": "planning_structure",
    "answer_cardinality": "answer_cardinality",
    "terminal_operation": "terminal_operation",
    "specialist_eligible": "specialist_eligible",
}


def model() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=40000, sublinear_tf=True)),
    ])
    return Pipeline([("features", features), ("classifier", LogisticRegression(max_iter=3000, class_weight="balanced", C=2.0))])


def binary_stats(y, pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "precision": float(p), "recall": float(r), "f1": float(f),
            "positive_predictions": int(np.sum(pred)), "positive_truth": int(np.sum(y))}


def threshold_from_oof(y: np.ndarray, prob: np.ndarray) -> tuple[float, dict]:
    candidates = []
    for threshold in np.arange(0.10, 0.951, 0.01):
        pred = prob >= threshold
        p, r, _, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        f05 = (1.25 * p * r / (0.25 * p + r)) if p + r else 0
        candidates.append((p >= 0.85, f05, p, r, -threshold, threshold))
    selected = max(candidates)[-1]
    return float(selected), binary_stats(y, prob >= selected)


def load_judgments(path: Path, arm: str) -> dict:
    result = {}
    for filename in glob.glob(str(path / "*.json")):
        row = json.load(open(filename))
        if row.get("arm") == arm:
            result[row["question_id"]] = row["judge"]
    return result


def aggregate(route: dict, b47: dict, b82: dict, metadata: dict) -> dict:
    metrics = Counter()
    paired = {m: Counter() for m in ("correct", "factually_correct", "complete")}
    per_dataset = defaultdict(Counter)
    for qid, use_b82 in route.items():
        selected = b82[qid] if use_b82 else b47[qid]
        dataset = metadata[qid]["dataset"]
        metrics["routed_b82"] += bool(use_b82)
        for m in paired:
            metrics[m] += bool(selected[m])
            per_dataset[dataset][m] += bool(selected[m])
            if use_b82:
                delta = int(bool(b82[qid][m])) - int(bool(b47[qid][m]))
                paired[m]["gain" if delta > 0 else "loss" if delta < 0 else "tie"] += 1
        per_dataset[dataset]["records"] += 1
    return {"records": len(route), "routed_b82": metrics["routed_b82"],
            "strict_correct": metrics["correct"], "factually_correct": metrics["factually_correct"], "complete": metrics["complete"],
            "rates": {"strict": metrics["correct"] / len(route), "factual": metrics["factually_correct"] / len(route), "complete": metrics["complete"] / len(route)},
            "paired_when_selected": {m: dict(v) for m, v in paired.items()},
            "by_dataset": {d: dict(v) for d, v in per_dataset.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--eval-taxonomy", type=Path, required=True)
    ap.add_argument("--eval-questions", type=Path, required=True)
    ap.add_argument("--dev-questions", type=Path, required=True)
    ap.add_argument("--b47-judgments", type=Path, required=True)
    ap.add_argument("--b47-arm", default="b47")
    ap.add_argument("--b82-judgments", type=Path, required=True)
    ap.add_argument("--b82-arm", default="b82")
    ap.add_argument("--b82-records", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    train = [json.loads(x) for x in args.train.open() if x.strip()]
    eval_truth = {x["question_id"]: x for x in map(json.loads, args.eval_taxonomy.open())}
    for row in eval_truth.values():
        row["specialist_eligible"] = row["terminal_operation"] in {"arithmetic", "counting_aggregation"} or (
            row["answer_cardinality"] == "pair" and row["terminal_operation"] in {"mixed", "explanation"})
    eval_questions = {x["question_id"]: x for x in map(json.loads, args.eval_questions.open())}
    dev_ids = {x["question_id"] for x in map(json.loads, args.dev_questions.open())}
    qids = list(eval_questions)
    x_train = [x["question"] for x in train]
    x_eval = [eval_questions[q]["question"] for q in qids]
    args.output.mkdir(parents=True, exist_ok=True)
    models = args.output / "models"
    models.mkdir(exist_ok=True)
    report = {"training_records": len(train), "evaluation_records": len(qids), "input_at_deployment": "question_text_only", "heads": {}}
    predictions = {q: {} for q in qids}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=88)
    eligibility_threshold = 0.5
    for head in HEADS:
        y = np.asarray([x[head] for x in train])
        clf = model()
        if head == "specialist_eligible":
            oof = cross_val_predict(clf, x_train, y, cv=cv, method="predict_proba", n_jobs=5)
            positive_index = list(np.unique(y)).index(True)
            eligibility_threshold, cv_stats = threshold_from_oof(y.astype(bool), oof[:, positive_index])
            clf.fit(x_train, y)
            proba = clf.predict_proba(x_eval)[:, list(clf.classes_).index(True)]
            pred = proba >= eligibility_threshold
            truth = np.asarray([bool(eval_truth[q][head]) for q in qids])
            head_report = {"selected_threshold_from_training_oof": eligibility_threshold, "training_oof": cv_stats,
                           "evaluation": binary_stats(truth, pred), "confusion_matrix": confusion_matrix(truth, pred).tolist()}
            for q, value, probability in zip(qids, pred, proba):
                predictions[q][head] = bool(value)
                predictions[q]["specialist_probability"] = float(probability)
        else:
            clf.fit(x_train, y)
            pred = clf.predict(x_eval)
            truth = np.asarray([eval_truth[q][head] for q in qids])
            head_report = {"evaluation_accuracy": float(accuracy_score(truth, pred)),
                           "classification_report": classification_report(truth, pred, output_dict=True, zero_division=0),
                           "labels": list(clf.classes_), "confusion_matrix": confusion_matrix(truth, pred, labels=clf.classes_).tolist()}
            for q, value in zip(qids, pred): predictions[q][head] = str(value)
        joblib.dump(clf, models / f"{head}.joblib")
        report["heads"][head] = head_report

    # Compare direct binary eligibility with eligibility derived from predicted taxonomy heads.
    derived = {q: predictions[q]["terminal_operation"] in {"arithmetic", "counting_aggregation"} or (
        predictions[q]["answer_cardinality"] == "pair" and predictions[q]["terminal_operation"] in {"mixed", "explanation"}) for q in qids}
    truth_route = {q: bool(eval_truth[q]["specialist_eligible"]) for q in qids}
    report["derived_route_evaluation"] = binary_stats(np.asarray(list(truth_route.values())), np.asarray(list(derived.values())))

    b47 = load_judgments(args.b47_judgments, args.b47_arm)
    b82 = load_judgments(args.b82_judgments, args.b82_arm)
    records = {}
    for filename in args.b82_records.glob("*.json"):
        row = json.loads(filename.read_text())
        records[row["id"]] = row
    missing = set(qids) - set(b47) | (set(qids) - set(b82)) | (set(qids) - set(records))
    if missing: raise SystemExit(f"missing evaluation artifacts: {len(missing)}")
    predicted_route = {q: bool(predictions[q]["specialist_eligible"]) for q in qids}
    guarded_route = {}
    derived_guarded_route = {}
    rejected = Counter()
    for q, route in predicted_route.items():
        if route:
            row = records[q]
            reasons = reject_b82_output(row["answer"], row["generation"]["solve"].get("finish_reason"))
            if reasons:
                route = False
                rejected.update(reasons)
        guarded_route[q] = route
        derived_route = derived[q]
        if derived_route:
            row = records[q]
            if reject_b82_output(row["answer"], row["generation"]["solve"].get("finish_reason")):
                derived_route = False
        derived_guarded_route[q] = derived_route
    legacy_route = {q: eval_truth[q]["legacy_b83_policy"]["intended_route"] == "b82" for q in qids}
    oracle_outcome_route = {q: bool(b82[q]["correct"]) and not bool(b47[q]["correct"]) for q in qids}
    report["route_agreement"] = {
        "with_taxonomy_eligibility": binary_stats(np.asarray(list(truth_route.values())), np.asarray(list(predicted_route.values()))),
        "with_historical_b83_keyword_route": binary_stats(np.asarray(list(legacy_route.values())), np.asarray(list(predicted_route.values()))),
        "with_strict_gain_only_route": binary_stats(np.asarray(list(oracle_outcome_route.values())), np.asarray(list(predicted_route.values()))),
    }
    report["frozen_answer_simulation"] = {}
    for split, split_ids in (("full1514", set(qids)), ("development150", dev_ids), ("heldout1364", set(qids) - dev_ids)):
        subset = lambda route: {q: v for q, v in route.items() if q in split_ids}
        report["frozen_answer_simulation"][split] = {
            "b47_only": aggregate({q: False for q in split_ids}, b47, b82, eval_questions),
            "historical_b83_route_with_current_frozen_judgments": aggregate(subset(legacy_route), b47, b82, eval_questions),
            "taxonomy_oracle_route": aggregate(subset(truth_route), b47, b82, eval_questions),
            "taxonomy_classifier_derived_route": aggregate(subset(derived), b47, b82, eval_questions),
            "taxonomy_classifier_derived_route_plus_output_guard": aggregate(subset(derived_guarded_route), b47, b82, eval_questions),
            "classifier_route": aggregate(subset(predicted_route), b47, b82, eval_questions),
            "classifier_route_plus_output_guard": aggregate(subset(guarded_route), b47, b82, eval_questions),
        }
    report["frozen_answer_simulation"]["output_guard_rejections"] = {
        "count": sum(predicted_route[q] and not guarded_route[q] for q in qids), "reasons": dict(rejected)}

    errors = []
    for q in qids:
        if predicted_route[q] != truth_route[q]:
            errors.append({"question_id": q, "dataset": eval_questions[q]["dataset"], "question": eval_questions[q]["question"],
                           "truth": truth_route[q], "prediction": predicted_route[q],
                           "probability": predictions[q]["specialist_probability"],
                           "taxonomy_truth": {h: eval_truth[q][h] for h in ("planning_structure", "answer_cardinality", "terminal_operation")},
                           "taxonomy_prediction": {h: predictions[q][h] for h in ("planning_structure", "answer_cardinality", "terminal_operation")},
                           "b47_strict": bool(b47[q]["correct"]), "b82_strict": bool(b82[q]["correct"])})
    errors.sort(key=lambda x: abs(x["probability"] - eligibility_threshold), reverse=True)
    (args.output / "route_errors.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in errors))
    (args.output / "predictions.jsonl").write_text("".join(json.dumps({"question_id": q, **predictions[q],
        "derived_specialist_eligible": derived[q], "truth_specialist_eligible": truth_route[q]}, ensure_ascii=False) + "\n" for q in qids))
    (args.output / "REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
