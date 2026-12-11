#!/usr/bin/env python3
"""Summarize full and original-subset B105 results."""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path

from common.evaluation.score_answers import exact_match, word_f1


def literal_f1(prediction: str, reference: str) -> float:
    def normalize(value: str) -> list[str]:
        value = "".join(character for character in value.lower() if character not in set(string.punctuation))
        return re.sub(r"\b(a|an|the)\b", " ", value).split()
    predicted, expected = Counter(normalize(prediction)), Counter(normalize(reference))
    overlap = sum((predicted & expected).values())
    precision = overlap / sum(predicted.values()) if predicted else 0
    recall = overlap / sum(expected.values()) if expected else 0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0


def load(root: Path, key: str) -> dict[str, dict]:
    return {row[key]: row for path in root.glob("*.json") for row in [json.loads(path.read_text())]}


def score(ids: set[str], predictions: dict, judgments: dict) -> dict:
    count = len(ids)
    return {
        "questions": count,
        "exact_count": sum(exact_match(predictions[i]["answer"], predictions[i]["reference_answer"]) for i in ids),
        "word_f1": sum(word_f1(predictions[i]["answer"], predictions[i]["reference_answer"]) for i in ids) / count,
        "official_literal_f1": sum(literal_f1(predictions[i]["answer"], str(predictions[i]["reference_answer"])) for i in ids) / count,
        "strict_count": sum(judgments[i]["judge"]["correct"] for i in ids),
        "factual_count": sum(judgments[i]["judge"]["factually_correct"] for i in ids),
        "complete_count": sum(judgments[i]["judge"]["complete"] for i in ids),
        "empty_answers": sum(not predictions[i]["answer"].strip() for i in ids),
    }


def markdown_row(label: str, row: dict) -> str:
    n = row["questions"]
    return (
        f'| {label} | {n} | {100*row["exact_count"]/n:.2f}% ({row["exact_count"]}) | '
        f'{100*row["word_f1"]:.2f}% | {100*row["official_literal_f1"]:.2f}% | '
        f'{100*row["strict_count"]/n:.2f}% ({row["strict_count"]}) | '
        f'{100*row["factual_count"]/n:.2f}% ({row["factual_count"]}) | '
        f'{100*row["complete_count"]/n:.2f}% ({row["complete_count"]}) | {row["empty_answers"]} |'
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    predictions = load(args.experiment / "evaluation/records", "id")
    judgments = load(args.experiment / "evaluation/judgments", "question_id")
    rows = [json.loads(line) for line in (args.experiment / "data/input.jsonl").open()]
    full_ids = {row["id"] for row in rows}
    original_ids = {row["id"] for row in rows[:1514]}
    if len(predictions) != 2271 or len(judgments) != 2271 or set(predictions) != full_ids or set(judgments) != full_ids:
        raise RuntimeError({"predictions": len(predictions), "judgments": len(judgments), "input": len(full_ids)})
    frameworks = [row.get("framework", "") for row in predictions.values()]
    visual_priority = any("visual-priority" in value for value in frameworks)
    shared_search = any("shared B82 SEARCH" in value for value in frameworks)
    family = "Qwen3.5-2B" if "q35" in args.experiment.name.lower() else "Qwen3-2B"
    role_mode = "trained-B82" if "trained_b82" in args.experiment.name.lower() else "prompt-only B82"
    system_name = (
        f"B108 visual-priority shared-SEARCH {role_mode}-VT {family}" if visual_priority else
        "B107 shared-SEARCH prompt B82-VT Qwen3-2B" if shared_search else
        "B105 prompt-only B82-VT Qwen3-2B"
    )
    result = {
        "status": "PASS",
        "system": system_name,
        "full2271": score(full_ids, predictions, judgments),
        "original1514": score(original_ids, predictions, judgments),
    }
    (args.experiment / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"# {system_name}", "",
        (
            f"Current B82 SEARCH drives both routes; {role_mode} grounding/solve uses VisDoM-style visual priority and rejects missing or conflicting text. Native thinking is disabled."
            if visual_priority else
            "Current B82 SEARCH output drives both visual location and BM25 retrieval; generic prompt text grounding and guarded Qwen3-2B solve. Native thinking is disabled."
            if shared_search else
            "Frozen prompt-B82 direct/visual traces plus frozen BM25 textual evidence, followed by one prompt-defined provenance-aware Qwen3-2B solver. Native thinking is disabled."
        ), "",
        "| Evaluation | N | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        markdown_row("Full VisDoMBench", result["full2271"]),
        markdown_row("Original subset", result["original1514"]),
    ]
    markdown = "\n".join(lines) + "\n"
    (args.experiment / "RESULTS.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
