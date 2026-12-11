#!/usr/bin/env python3
"""Aggregate direct-reader versus evidence-reasoner results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.evaluation.score_answers import normalize_answer, word_f1


def load(directory: Path, ids: list[str]) -> dict[str, dict]:
    return {qid: json.loads((directory / f"{qid}.json").read_text()) for qid in ids}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--arm", action="append", nargs=2, metavar=("NAME", "RECORDS"), required=True)
    parser.add_argument("--semantic", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selected = json.loads(args.selection.read_text())["questions"]
    ids = [row["question_id"] for row in selected]
    arms = {name: load(Path(directory), ids) for name, directory in args.arm}
    judgments = {}
    if args.semantic and args.semantic.exists():
        for line in args.semantic.read_text().splitlines():
            row = json.loads(line)
            judgments[(row["arm"], row["question_id"])] = row["judge"]

    result = {"questions": len(ids), "arms": {}, "paired_vs_b40_v2": {}}
    datasets = ("all", "paper_tab", "spiqa", "slidevqa")
    for name, records in arms.items():
        result["arms"][name] = {}
        for dataset in datasets:
            subset = [qid for qid in ids if dataset == "all" or records[qid]["dataset"] == dataset]
            judged = [judgments[(name, qid)] for qid in subset if (name, qid) in judgments]
            result["arms"][name][dataset] = {
                "questions": len(subset),
                "word_f1": sum(word_f1(records[qid]["answer"], records[qid]["reference_answer"]) for qid in subset) / len(subset),
                "exact_matches": sum(normalize_answer(records[qid]["answer"]) == normalize_answer(records[qid]["reference_answer"]) for qid in subset),
                "mean_answer_words": sum(len(records[qid]["answer"].split()) for qid in subset) / len(subset),
                "semantic_valid": len(judged),
                "strict_correct": sum(row["correct"] for row in judged),
                "factually_correct": sum(row["factually_correct"] for row in judged),
                "complete": sum(row["complete"] for row in judged),
            }

    baseline = arms["b40_v2"]
    for candidate_name in (name for name in arms if name != "b40_v2"):
        candidate = arms[candidate_name]
        result["paired_vs_b40_v2"][candidate_name] = {}
        for dataset in datasets:
            subset = [qid for qid in ids if dataset == "all" or baseline[qid]["dataset"] == dataset]
            deltas = [
                word_f1(candidate[qid]["answer"], candidate[qid]["reference_answer"])
                - word_f1(baseline[qid]["answer"], baseline[qid]["reference_answer"])
                for qid in subset
            ]
            paired_judged = [qid for qid in subset if ("b40_v2", qid) in judgments and (candidate_name, qid) in judgments]
            result["paired_vs_b40_v2"][candidate_name][dataset] = {
                "mean_word_f1_delta": sum(deltas) / len(deltas),
                "word_f1_gains": sum(delta > 0 for delta in deltas),
                "word_f1_losses": sum(delta < 0 for delta in deltas),
                "word_f1_ties": sum(delta == 0 for delta in deltas),
                "semantic_strict_gains": sum(
                    judgments[(candidate_name, qid)]["correct"] and not judgments[("b40_v2", qid)]["correct"]
                    for qid in paired_judged
                ),
                "semantic_strict_losses": sum(
                    judgments[("b40_v2", qid)]["correct"] and not judgments[(candidate_name, qid)]["correct"]
                    for qid in paired_judged
                ),
                "semantic_strict_ties": sum(
                    judgments[("b40_v2", qid)]["correct"] == judgments[(candidate_name, qid)]["correct"]
                    for qid in paired_judged
                ),
            }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
