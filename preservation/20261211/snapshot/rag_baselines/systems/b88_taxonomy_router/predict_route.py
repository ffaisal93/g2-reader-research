#!/usr/bin/env python3
"""Route one or more questions with the trained B88 CPU taxonomy classifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--question")
    args = ap.parse_args()
    questions = [args.question] if args.question else [x.strip() for x in sys.stdin if x.strip()]
    if not questions:
        raise SystemExit("provide --question or newline-delimited questions on stdin")
    models = {name: joblib.load(args.models / f"{name}.joblib") for name in (
        "planning_structure", "answer_cardinality", "terminal_operation")}
    labels = {name: estimator.predict(questions) for name, estimator in models.items()}
    probabilities = {name: estimator.predict_proba(questions) for name, estimator in models.items()}
    for i, question in enumerate(questions):
        operation = str(labels["terminal_operation"][i])
        cardinality = str(labels["answer_cardinality"][i])
        specialist = operation in {"arithmetic", "counting_aggregation"} or (
            cardinality == "pair" and operation in {"mixed", "explanation"})
        result = {"question": question, "route": "b82" if specialist else "b47",
                  "planning_structure": str(labels["planning_structure"][i]),
                  "answer_cardinality": cardinality, "terminal_operation": operation,
                  "probabilities": {name: {str(c): float(p) for c, p in zip(models[name].classes_, probabilities[name][i])}
                                    for name in models}}
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
