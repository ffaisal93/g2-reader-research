#!/usr/bin/env python3
"""Summarize the two full VisDoM reader arms."""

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
        value = value.lower()
        value = "".join(character for character in value if character not in set(string.punctuation))
        value = re.sub(r"\b(a|an|the)\b", " ", value)
        return " ".join(value.split()).split()
    predicted, expected = Counter(normalize(prediction)), Counter(normalize(reference))
    overlap = sum((predicted & expected).values())
    precision = overlap / sum(predicted.values()) if predicted else 0
    recall = overlap / sum(expected.values()) if expected else 0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0


def load(path: Path, key: str) -> dict:
    values = {}
    for source in path.glob("*.json"):
        row = json.loads(source.read_text()); values[row[key]] = row
    return values


def score(ids: set[str], predictions: dict, judgments: dict) -> dict:
    return {
        "questions": len(ids),
        "exact_count": sum(exact_match(predictions[i]["answer"], predictions[i]["reference_answer"]) for i in ids),
        "word_f1": sum(word_f1(predictions[i]["answer"], predictions[i]["reference_answer"]) for i in ids) / len(ids),
        "official_literal_f1": sum(literal_f1(predictions[i]["answer"], str(predictions[i]["reference_answer"])) for i in ids) / len(ids),
        "strict_count": sum(judgments[i]["judge"]["correct"] for i in ids),
        "factual_count": sum(judgments[i]["judge"]["factually_correct"] for i in ids),
        "complete_count": sum(judgments[i]["judge"]["complete"] for i in ids),
        "empty_answers": sum(not predictions[i]["answer"].strip() for i in ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--q3-label", default="Qwen3-2B")
    parser.add_argument("--q35-label", default="Qwen3.5-2B")
    parser.add_argument("--q3-model", default="Qwen3-VL-2B-Instruct")
    parser.add_argument("--q35-model", default="Qwen3.5-2B")
    parser.add_argument("--title-suffix", default="")
    args = parser.parse_args()
    diagnostic_rows = [json.loads(line) for line in (args.experiment / "data/full2271_diagnostic.jsonl").open()]
    original_ids = {row["id"] for row in diagnostic_rows[:1514]}
    if len(original_ids) != 1514:
        raise RuntimeError(f"Expected 1,514 original IDs, got {len(original_ids)}")
    results = {}
    original_results = {}
    generic_instruction = False
    for family in ("q3", "q35"):
        predictions = load(args.experiment / f"evaluation/{family}/records", "id")
        generic_instruction = generic_instruction or any(
            "dataset-independent" in row.get("framework", "") for row in predictions.values()
        )
        judgments = load(args.experiment / f"evaluation/judgments/{family}", "question_id")
        ids = set(predictions) & set(judgments)
        if len(ids) != 2271:
            raise RuntimeError((family, len(predictions), len(judgments), len(ids)))
        results[family] = score(ids, predictions, judgments)
        original_results[family] = score(original_ids, predictions, judgments)
    framework = (
        "VisDoM visual+text+fusion with one dataset-independent answer instruction and matched 1003520 visual pixel cap"
        if generic_instruction else
        "released VisDoM visual+text+fusion prompts with matched 1003520 visual pixel cap"
    )
    value = {
        "status": "PASS", "questions": 2271,
        "framework": framework,
        "retrieval": "ColQwen2-v0.1 top5 visual + BM25 top5 text",
        "reader_models": {"q3": args.q3_model, "q35": args.q35_model},
        "official_repo_commit": "2d809ac87360d54b0765e9be1cab75808d37642a",
        "results": results,
        "original1514_results": original_results,
    }
    (args.experiment / "RESULTS.json").write_text(json.dumps(value, indent=2) + "\n")
    title = "VisDoM with one dataset-independent instruction" if generic_instruction else "VisDoM system with 2B readers"
    title += args.title_suffix
    instruction_description = (
        "One shared answer instruction for every dataset"
        if generic_instruction else
        "Released dataset-specific answer instructions"
    )
    lines = [
        f"# {title} on full VisDoMBench", "",
        f"{instruction_description}; shared released evidence/reasoning and fusion templates; ColQwen2-v0.1 top-five visual pages at the same 1,003,520-pixel cap as B47/B82, and BM25 top-five 3,000/300 text chunks.", "",
        "| Reader | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family, label in (("q3", args.q3_label), ("q35", args.q35_label)):
        row = results[family]; n = row["questions"]
        lines.append(
            f'| {label} | {100*row["exact_count"]/n:.2f}% ({row["exact_count"]}) | '
            f'{100*row["word_f1"]:.2f}% | {100*row["official_literal_f1"]:.2f}% | '
            f'{100*row["strict_count"]/n:.2f}% ({row["strict_count"]}) | '
            f'{100*row["factual_count"]/n:.2f}% ({row["factual_count"]}) | '
            f'{100*row["complete_count"]/n:.2f}% ({row["complete_count"]}) | {row["empty_answers"]} |'
        )
    lines.extend([
        "", "## Original 1,514-question subset", "",
        "| Reader | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for family, label in (("q3", args.q3_label), ("q35", args.q35_label)):
        row = original_results[family]; n = row["questions"]
        lines.append(
            f'| {label} | {100*row["exact_count"]/n:.2f}% ({row["exact_count"]}) | '
            f'{100*row["word_f1"]:.2f}% | {100*row["official_literal_f1"]:.2f}% | '
            f'{100*row["strict_count"]/n:.2f}% ({row["strict_count"]}) | '
            f'{100*row["factual_count"]/n:.2f}% ({row["factual_count"]}) | '
            f'{100*row["complete_count"]/n:.2f}% ({row["complete_count"]}) | {row["empty_answers"]} |'
        )
    markdown = "\n".join(lines) + "\n"
    (args.experiment / "RESULTS.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
