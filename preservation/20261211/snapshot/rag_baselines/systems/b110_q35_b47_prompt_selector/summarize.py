#!/usr/bin/env python3
"""Score frozen Qwen3.5 B98/B96 on B47 versus prompt-only B82."""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path

from common.evaluation.score_answers import exact_match, word_f1 as project_word_f1


THRESHOLD = 0.007011796960461977


def load_rows(paths):
    rows = {}
    for path in paths:
        for source in path.glob("*.json"):
            row = json.loads(source.read_text())
            rows[row.get("id", row.get("question_id"))] = row
    return rows


def load_arm(path, arm):
    rows = {}
    for source in path.glob("*.json"):
        row = json.loads(source.read_text())
        if row.get("arm") == arm:
            rows[row["question_id"]] = row
    return rows


def normalize(value):
    value = str(value).lower()
    value = "".join(c for c in value if c not in set(string.punctuation))
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def official_f1(prediction, reference):
    predicted, expected = Counter(normalize(prediction).split()), Counter(normalize(reference).split())
    overlap = sum((predicted & expected).values())
    precision = overlap / sum(predicted.values()) if predicted else 0
    recall = overlap / sum(expected.values()) if expected else 0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--b102", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()

    traces = load_rows([args.experiment / "traces"])
    selector = load_rows([args.experiment / "selector"])
    old_b47_j = load_arm(
        args.project / "training_packets/qwen35_b40_b47_optimized_20261022/evaluation/full1514_semantic/records",
        "q35_best",
    )
    old_prompt_j = load_rows([
        args.project / "experiments/b85_b82_qwen3_qwen35_comparison/evaluation/prompt_qwen35_b82/judgments"
    ])
    new_b47_j = load_rows([args.b102 / "evaluation/judgments/q35_b47"])
    new_prompt_j = load_rows([args.b102 / "evaluation/judgments/q35_prompt_b82"])
    b47_j = {**old_b47_j, **new_b47_j}
    prompt_j = {**old_prompt_j, **new_prompt_j}
    ids = set(traces) & set(selector) & set(b47_j) & set(prompt_j)
    if len(ids) != 2271:
        raise RuntimeError({"aligned": len(ids), "traces": len(traces), "selector": len(selector),
                            "b47_j": len(b47_j), "prompt_j": len(prompt_j)})

    prompt_routes = strict = factual = complete = exact = 0
    project_f1 = literal_f1 = 0.0
    fields = ("questions", "prompt_routes", "strict", "factual", "complete", "exact")
    subset = {name: {field: 0 for field in fields} | {"word_f1_sum": 0.0, "official_f1_sum": 0.0}
              for name in ("old1514", "new757")}
    for identifier in ids:
        use_prompt = float(selector[identifier]["probability_planned"]) >= THRESHOLD
        prompt_routes += int(use_prompt)
        trace = traces[identifier]
        answer = trace["answer"] if use_prompt else trace["direct_answer_draft"]
        judge = (prompt_j if use_prompt else b47_j)[identifier]["judge"]
        strict += int(judge["correct"])
        factual += int(judge["factually_correct"])
        complete += int(judge["complete"])
        exact += int(exact_match(answer, trace["reference_answer"]))
        project_f1 += project_word_f1(answer, trace["reference_answer"])
        literal_f1 += official_f1(answer, trace["reference_answer"])
        key = "new757" if trace["dataset"] in {"feta_tab", "scigraphqa"} else "old1514"
        subset[key]["questions"] += 1
        subset[key]["prompt_routes"] += int(use_prompt)
        subset[key]["strict"] += int(judge["correct"])
        subset[key]["factual"] += int(judge["factually_correct"])
        subset[key]["complete"] += int(judge["complete"])
        subset[key]["exact"] += int(exact_match(answer, trace["reference_answer"]))
        subset[key]["word_f1_sum"] += project_word_f1(answer, trace["reference_answer"])
        subset[key]["official_f1_sum"] += official_f1(answer, trace["reference_answer"])

    n = len(ids)
    result = {
        "status": "PASS", "system": "Qwen3.5 B98 selector: B47 versus prompt-only B82",
        "questions": n, "threshold": THRESHOLD,
        "prompt_b82_routes": prompt_routes, "b47_routes": n - prompt_routes,
        "exact_count": exact, "exact_percent": 100 * exact / n,
        "word_f1_percent": 100 * project_f1 / n,
        "official_literal_f1_percent": 100 * literal_f1 / n,
        "strict_count": strict, "strict_percent": 100 * strict / n,
        "factual_count": factual, "factual_percent": 100 * factual / n,
        "complete_count": complete, "complete_percent": 100 * complete / n,
        "subsets": subset, "evaluation_labels_used_for_routing": False,
    }
    (args.experiment / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    old = subset["old1514"]
    md = f"""# Qwen3.5 B98: B47 versus prompt-only B82

| Evaluation | Questions | B47 routes | Prompt-B82 routes | EM | Word F1 | Official F1 | Strict | Factual | Complete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full VisDoMBench | {n} | {n-prompt_routes} | {prompt_routes} | {100*exact/n:.2f}% ({exact}) | {100*project_f1/n:.2f}% | {100*literal_f1/n:.2f}% | {100*strict/n:.2f}% ({strict}) | {100*factual/n:.2f}% ({factual}) | {100*complete/n:.2f}% ({complete}) |
| Original subset | {old['questions']} | {old['questions']-old['prompt_routes']} | {old['prompt_routes']} | {100*old['exact']/old['questions']:.2f}% ({old['exact']}) | {100*old['word_f1_sum']/old['questions']:.2f}% | {100*old['official_f1_sum']/old['questions']:.2f}% | {100*old['strict']/old['questions']:.2f}% ({old['strict']}) | {100*old['factual']/old['questions']:.2f}% ({old['factual']}) | {100*old['complete']/old['questions']:.2f}% ({old['complete']}) |

Frozen Qwen3.5 B98/B96 selector and training-side threshold; no evaluation label or judgment is used for routing.
"""
    (args.experiment / "RESULTS.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
