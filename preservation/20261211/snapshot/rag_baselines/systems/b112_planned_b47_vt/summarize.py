#!/usr/bin/env python3
"""Summarize B112 and compare it with B108 and VisDoM-B47."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.evaluation.score_answers import exact_match, word_f1


def load(path: Path, key: str) -> dict[str, dict]:
    result = {}
    for source in path.glob("*.json"):
        row = json.loads(source.read_text()); result[row[key]] = row
    return result


def metrics(ids: set[str], predictions: dict, judgments: dict) -> dict:
    n = len(ids)
    return {
        "questions": n,
        "exact_count": sum(exact_match(predictions[q]["answer"], predictions[q]["reference_answer"]) for q in ids),
        "word_f1": sum(word_f1(predictions[q]["answer"], predictions[q]["reference_answer"]) for q in ids) / n,
        "strict_count": sum(bool(judgments[q]["judge"]["correct"]) for q in ids),
        "factual_count": sum(bool(judgments[q]["judge"]["factually_correct"]) for q in ids),
        "complete_count": sum(bool(judgments[q]["judge"]["complete"]) for q in ids),
    }


def paired(ids: set[str], candidate: dict, baseline: dict, field: str) -> dict:
    gain = sum(not baseline[q]["judge"][field] and candidate[q]["judge"][field] for q in ids)
    loss = sum(baseline[q]["judge"][field] and not candidate[q]["judge"][field] for q in ids)
    return {"gains": gain, "losses": loss, "net": gain - loss, "ties": len(ids) - gain - loss}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--b108-q3", type=Path, required=True)
    parser.add_argument("--b108-q35", type=Path, required=True)
    parser.add_argument("--b108-trained-q3", type=Path, required=True)
    parser.add_argument("--b108-trained-q35", type=Path, required=True)
    parser.add_argument("--visdom", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.diagnostic.open() if line.strip()]
    full_ids = {row["id"] for row in rows}; original_ids = {row["id"] for row in rows[:1514]}
    result = {"system": "B112 planned B47 visual/text readers + B108 visual-priority fusion", "arms": {}}
    b108_paths = {
        ("q3", "prompt_b82"): args.b108_q3, ("q35", "prompt_b82"): args.b108_q35,
        ("q3", "trained_b82"): args.b108_trained_q3, ("q35", "trained_b82"): args.b108_trained_q35,
    }
    for family in ("q3", "q35"):
        for variant in ("prompt_b82", "trained_b82"):
            label = f"{family}_{variant}"; result["arms"][label] = {}
            pred_dir = family if variant == "prompt_b82" else f"{family}_trained_b82"
            pred = load(args.experiment / f"evaluation/{pred_dir}/records", "id")
            judge = load(args.experiment / f"evaluation/judgments/{pred_dir}", "question_id")
            b108 = load(b108_paths[(family, variant)], "question_id")
            visdom = load(args.visdom / family, "question_id")
            if not (set(pred) == set(judge) == set(b108) == set(visdom) == full_ids):
                raise RuntimeError({label: [len(pred), len(judge), len(b108), len(visdom), len(full_ids)]})
            for suite, ids in (("full2271", full_ids), ("original1514", original_ids)):
                result["arms"][label][suite] = {
                    "metrics": metrics(ids, pred, judge),
                    "vs_b108": {field: paired(ids, judge, b108, field) for field in ("correct", "factually_correct", "complete")},
                    "vs_visdom_b47": {field: paired(ids, judge, visdom, field) for field in ("correct", "factually_correct", "complete")},
                }
    (args.experiment / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# B112 planned B47 visual/text reader evaluation", ""]
    for family in ("q3", "q35"):
        lines += [f"## {family}", "", "| B82 source | Suite | N | EM | Word-F1 | Strict | Factual | Complete |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for variant in ("prompt_b82", "trained_b82"):
            for suite in ("full2271", "original1514"):
                x = result["arms"][f"{family}_{variant}"][suite]["metrics"]; n = x["questions"]
                lines.append(
                    f"| {variant} | {suite} | {n} | {100*x['exact_count']/n:.2f}% ({x['exact_count']}) | {100*x['word_f1']:.2f}% | "
                    f"{100*x['strict_count']/n:.2f}% ({x['strict_count']}) | {100*x['factual_count']/n:.2f}% ({x['factual_count']}) | "
                    f"{100*x['complete_count']/n:.2f}% ({x['complete_count']}) |"
                )
        lines.append("")
    (args.experiment / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
