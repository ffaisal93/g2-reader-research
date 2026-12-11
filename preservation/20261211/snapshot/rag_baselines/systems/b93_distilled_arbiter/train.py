#!/usr/bin/env python3
"""Distill training-side B92 teacher decisions into a lightweight selector."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


TAXONOMY_HEADS = (
    "planning_structure",
    "answer_cardinality",
    "terminal_operation",
    "specialist_eligible",
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def load_pairs(paths: list[Path]) -> dict[str, dict]:
    out = {}
    for root in paths:
        for path in root.glob("*.json"):
            row = json.loads(path.read_text())
            out[row["id"]] = row
    return out


def load_traces(paths: list[Path]) -> dict[str, dict]:
    out = {}
    for root in paths:
        for path in root.glob("*.json"):
            row = json.loads(path.read_text())
            out[row["id"]] = row
    return out


def load_decisions(root: Path) -> dict[str, dict]:
    out = {}
    for path in root.glob("*.json"):
        row = json.loads(path.read_text())
        out[row["id"]] = row
    return out


def preferred(row: dict, default: str) -> str:
    other = "b82" if default == "b47" else "b47"
    for metric in ("correct", "factually_correct", "complete"):
        d = bool(row[default]["judge"][metric])
        o = bool(row[other]["judge"][metric])
        if d != o:
            return other if o else default
    return default


def render(row: dict, trace: dict, representation: str) -> str:
    base = (
        "[QUESTION]\n" + row["question"] +
        "\n[B47 ANSWER]\n" + row["b47_answer"] +
        "\n[B82 ANSWER]\n" + row["b82_answer"]
    )
    if representation == "answers_evidence":
        base += (
            "\n[B82 EVIDENCE]\n" + str(trace.get("evidence", "")) +
            "\n[B82 LOCATION]\n" + str(trace.get("locate", ""))
        )
    return base


def load_taxonomy_models(root: Path) -> dict:
    models = {}
    for head in TAXONOMY_HEADS:
        path = root / f"{head}.joblib"
        if not path.is_file():
            raise FileNotFoundError(path)
        models[head] = joblib.load(path)
    return models


def taxonomy_features(questions: list[str], models: dict) -> tuple[np.ndarray, list[str]]:
    blocks = []
    names = []
    for head in TAXONOMY_HEADS:
        model = models[head]
        blocks.append(model.predict_proba(questions).astype(np.float32))
        names.extend(f"taxonomy:{head}:{label}" for label in model.classes_)
    return np.concatenate(blocks, axis=1), names


def numeric_features(row: dict, trace: dict) -> np.ndarray:
    import re
    q, a, b = row["question"], row["b47_answer"], row["b82_answer"]
    ev = str(trace.get("evidence", ""))
    nums = lambda x: set(re.findall(r"[-+]?\d+(?:\.\d+)?%?", x or ""))
    na, nb, ne = nums(a), nums(b), nums(ev)
    generation = trace.get("generation", {})
    solve = str(trace.get("solve_response", ""))
    search = str(trace.get("search", ""))
    locate = str(trace.get("locate", ""))
    finish_ok = lambda stage: float(generation.get(stage, {}).get("finish_reason") == "stop")
    return np.asarray([
        len(q.split()), len(a.split()), len(b.split()), len(ev.split()),
        len(search.split()), len(locate.split()), len(solve.split()),
        float(a.strip().lower() == b.strip().lower()),
        len(na), len(nb), len(na & nb), len(nb & ne), len(nb - ne),
        float(row.get("b82_output_valid", True)),
        finish_ok("search"), finish_ok("locate"), finish_ok("ground"), finish_ok("solve"),
    ], dtype=np.float32)


def outcome(routes: np.ndarray, rows: list[dict], default: str) -> tuple:
    other = "b82" if default == "b47" else "b47"
    selected = [other if use else default for use in routes]
    values = []
    for metric in ("correct", "factually_correct", "complete"):
        values.append(sum(bool(row[arm]["judge"][metric]) for row, arm in zip(rows, selected)))
    return tuple(values) + (-int(routes.sum()),)


def vectorizers(config: dict):
    word = TfidfVectorizer(ngram_range=(1, config["word_n"]), min_df=2, max_features=35000,
                           sublinear_tf=True, strip_accents="unicode")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, config["char_n"]), min_df=2,
                           max_features=50000, sublinear_tf=True)
    return word, char


def matrices(train_text, val_text, train_numeric, val_numeric, config):
    word, char = vectorizers(config)
    xtr = hstack([word.fit_transform(train_text), char.fit_transform(train_text), train_numeric]).tocsr()
    xva = hstack([word.transform(val_text), char.transform(val_text), val_numeric]).tocsr()
    return xtr, xva


def train_family(family, metadata, pairs, traces, decisions, default, taxonomy_root, output):
    rows_meta = [x for x in metadata if x["id"] in pairs and x["id"] in traces and x["id"] in decisions]
    rows = [pairs[x["id"]] for x in rows_meta]
    groups = np.asarray([x.get("document_id") or x.get("family_id") or x["id"] for x in rows_meta])
    other_choice = "planned" if default == "b47" else "direct"
    y = np.asarray([int(decisions[row["id"]]["arbiter"]["choice"] == other_choice) for row in rows])
    raw_numeric = np.stack([numeric_features(row, traces[row["id"]]) for row in rows])
    taxonomy_models = load_taxonomy_models(taxonomy_root)
    taxonomy, taxonomy_names = taxonomy_features([row["question"] for row in rows], taxonomy_models)
    raw_numeric = np.concatenate([raw_numeric, taxonomy], axis=1)
    numeric_mean = raw_numeric.mean(0)
    numeric_std = raw_numeric.std(0)
    numeric = (raw_numeric - numeric_mean) / np.maximum(numeric_std, 1e-5)
    configs = []
    for representation in ("answers", "answers_evidence"):
        for word_n in (1, 2):
            for char_n in (4, 5):
                for c in (0.1, 0.3, 1.0, 3.0):
                    for positive_weight in (2.0, 4.0, 8.0, 12.0):
                        configs.append({"representation": representation, "word_n": word_n,
                                        "char_n": char_n, "C": c,
                                        "positive_weight": positive_weight})
    folds = list(GroupKFold(n_splits=5).split(rows, y, groups))
    best = None
    cache = {}
    for config in configs:
        vec_key = (config["representation"], config["word_n"], config["char_n"])
        if vec_key not in cache:
            fold_matrices = []
            text = [render(row, traces[row["id"]], config["representation"]) for row in rows]
            for tr, va in folds:
                xtr, xva = matrices([text[i] for i in tr], [text[i] for i in va], numeric[tr], numeric[va], config)
                fold_matrices.append((tr, va, xtr, xva))
            cache[vec_key] = fold_matrices
        probability = np.zeros(len(rows), dtype=np.float32)
        for tr, va, xtr, xva in cache[vec_key]:
            model = LogisticRegression(solver="liblinear", max_iter=2000, C=config["C"],
                                       class_weight={0: 1.0, 1: config["positive_weight"]})
            model.fit(xtr, y[tr]); probability[va] = model.predict_proba(xva)[:, 1]
        thresholds = np.unique(np.r_[np.linspace(0.05, 0.95, 181), np.quantile(probability, np.linspace(0, 1, 101))])
        for threshold in thresholds:
            route = probability >= threshold
            if route.sum() < 3:
                continue
            score = outcome(route, rows, default)
            candidate = (score, config, float(threshold), probability.copy())
            if best is None or candidate[0] > best[0]:
                best = candidate
    score, config, threshold, oof_probability = best
    text = [render(row, traces[row["id"]], config["representation"]) for row in rows]
    word, char = vectorizers(config)
    x = hstack([word.fit_transform(text), char.fit_transform(text), numeric]).tocsr()
    model = LogisticRegression(solver="liblinear", max_iter=3000, C=config["C"],
                               class_weight={0: 1.0, 1: config["positive_weight"]})
    model.fit(x, y)
    artifact = {"family": family, "default": default, "config": config, "threshold": threshold,
                "word": word, "char": char, "model": model,
                "numeric_mean": numeric_mean, "numeric_std": numeric_std,
                "taxonomy_models": taxonomy_models,
                "taxonomy_feature_names": taxonomy_names}
    joblib.dump(artifact, output / f"{family}.joblib")
    route = oof_probability >= threshold
    return {"family": family, "default": default, "records": len(rows),
            "label_counts": dict(Counter("switch" if x else "default" for x in y)),
            "selected_config": config, "threshold": threshold, "oof_route_count": int(route.sum()),
            "oof_counts": {"strict": score[0], "factual": score[1], "complete": score[2]},
            "oof_default_counts": {"strict": outcome(np.zeros(len(rows), dtype=bool), rows, default)[0],
                                   "factual": outcome(np.zeros(len(rows), dtype=bool), rows, default)[1],
                                   "complete": outcome(np.zeros(len(rows), dtype=bool), rows, default)[2]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=Path, required=True); ap.add_argument("--synthetic", type=Path, required=True)
    ap.add_argument("--qwen3-pairs", type=Path, action="append", required=True)
    ap.add_argument("--qwen35-pairs", type=Path, action="append", required=True)
    ap.add_argument("--qwen3-traces", type=Path, action="append", required=True)
    ap.add_argument("--qwen35-traces", type=Path, action="append", required=True)
    ap.add_argument("--teacher-decisions", type=Path, required=True,
                    help="Directory containing train/qwen3 and train/qwen35 B92 decisions")
    ap.add_argument("--taxonomy-root", type=Path, required=True,
                    help="Directory containing qwen3/ and qwen35/ model directories")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    metadata = read_jsonl(args.seed) + read_jsonl(args.synthetic)
    reports = {}
    for family, default in (("qwen3", "b47"), ("qwen35", "b82")):
        reports[family] = train_family(family, metadata, load_pairs(getattr(args, f"{family}_pairs")),
                                       load_traces(getattr(args, f"{family}_traces")),
                                       load_decisions(args.teacher_decisions / family), default,
                                       args.taxonomy_root / family / "models", args.output)
    manifest = {"status": "FROZEN_BEFORE_EVALUATION", "evaluation_records_read": False,
                "teacher_eval_decisions_used": False,
                "deployment_uses_teacher": False,
                "training_records": len(metadata), "families": reports}
    raw = json.dumps(manifest, sort_keys=True).encode()
    manifest["freeze_sha256"] = hashlib.sha256(raw).hexdigest()
    (args.output / "FROZEN_TRAINING_REPORT.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
