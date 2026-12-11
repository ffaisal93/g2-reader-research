#!/usr/bin/env python3
"""Summarize the missing 757 and the complete 2,271-question VisDoMBench."""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter, defaultdict
from pathlib import Path

from common.evaluation.score_answers import exact_match as project_exact
from common.evaluation.score_answers import word_f1 as project_word_f1


ARMS = (
    "q3_base", "q3_prompt_b82", "q3_b47", "q3_trained_b82", "q3_b98",
    "q35_base", "q35_prompt_b82", "q35_b47", "q35_trained_b82", "q35_b98",
)
OLD_JUDGE = {
    "q3_base": (553, 694, 917), "q3_prompt_b82": (628, 758, 933),
    "q3_b47": (667, 798, 1092), "q3_trained_b82": (617, 764, 1011),
    "q3_b98": (670, 803, 1086), "q35_base": (610, 756, 902),
    "q35_prompt_b82": (635, 813, 776), "q35_b47": (702, 793, 1127),
    "q35_trained_b82": (766, 891, 1096), "q35_b98": (771, 894, 1103),
}
LABELS = {
    "base": "Base", "prompt_b82": "Prompt-only B82", "b47": "B47",
    "trained_b82": "Trained B82", "b98": "B98 B47/B82 selector",
}


def normalize(value: str) -> str:
    value = value.lower()
    value = "".join(character for character in value if character not in set(string.punctuation))
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def word_f1(prediction: str, reference: str) -> float:
    predicted = Counter(normalize(prediction).split())
    expected = Counter(normalize(reference).split())
    overlap = sum((predicted & expected).values())
    precision = overlap / sum(predicted.values()) if predicted else 0.0
    recall = overlap / sum(expected.values()) if expected else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def records(path: Path) -> dict:
    rows = {}
    for source in path.glob("*.json"):
        row = json.loads(source.read_text())
        identifier = row.get("id", row.get("question_id"))
        rows[identifier] = row
    return rows


def judgments(path: Path) -> dict:
    return {
        row["question_id"]: row["judge"]
        for row in (json.loads(source.read_text()) for source in path.glob("*.json"))
    }


def prediction_path(experiment: Path, arm: str) -> Path:
    if arm.endswith(("_base", "_b47", "_b98")):
        return experiment / "evaluation" / "arms" / arm / "records"
    return experiment / "evaluation" / arm / "records"


def metrics(rows: dict, judge: dict) -> dict:
    identifiers = set(rows) & set(judge)
    if len(identifiers) != 757:
        raise RuntimeError((len(identifiers), len(rows), len(judge)))
    grouped = defaultdict(list)
    for identifier in identifiers:
        grouped[rows[identifier]["dataset"]].append(identifier)

    def score(ids):
        count = len(ids)
        return {
            "questions": count,
            "exact_count": sum(project_exact(rows[i]["answer"], rows[i]["reference_answer"]) for i in ids),
            "word_f1_sum": sum(project_word_f1(rows[i]["answer"], rows[i]["reference_answer"]) for i in ids),
            "official_literal_word_f1_sum": sum(word_f1(rows[i]["answer"], str(rows[i]["reference_answer"])) for i in ids),
            "strict_count": sum(judge[i]["correct"] for i in ids),
            "factual_count": sum(judge[i]["factually_correct"] for i in ids),
            "complete_count": sum(judge[i]["complete"] for i in ids),
        }

    result = score(identifiers)
    result["by_dataset"] = {dataset: score(ids) for dataset, ids in grouped.items()}
    return result


def old_prediction_paths(project: Path) -> dict:
    packet = project / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/complete1514"
    return {
        "q3_base": packet / "qwen3vl2b_base_visual/records",
        "q3_prompt_b82": project / "experiments/b85_b82_qwen3_qwen35_comparison/evaluation/prompt_qwen3_b82/records",
        "q3_b47": packet / "b47/records",
        "q3_trained_b82": project / "experiments/b82_modular_agent/evaluation/complete1514_selected/records",
        "q35_base": packet / "qwen35_2b_base_visual/records",
        "q35_prompt_b82": project / "experiments/b85_b82_qwen3_qwen35_comparison/evaluation/prompt_qwen35_b82/records",
        "q35_b47": project / "training_packets/qwen35_b40_b47_optimized_20261022/evaluation/full1514/q35_best/records",
        "q35_trained_b82": project / "experiments/b83_qwen35_2b_live_router/evaluation/complete1514/lr5e5/b82/records",
    }


def old_rows(project: Path) -> dict:
    result = {name: records(path) for name, path in old_prediction_paths(project).items()}
    selectors = {
        "q3": records(project / "experiments/b94_2b_candidate_selector/evaluation/qwen3"),
        "q35": records(project / "experiments/b96_balanced_2b_selector/evaluation/qwen35"),
    }
    for family, threshold in (("q3", 0.9416541626630937), ("q35", 0.007011796960461977)):
        direct = result[f"{family}_b47"]
        planned = result[f"{family}_trained_b82"]
        selector = selectors[family]
        aligned = set(direct) & set(planned) & set(selector)
        if len(aligned) != 1514:
            raise RuntimeError((family, len(aligned)))
        combined = {}
        for identifier in aligned:
            use_planned = float(selector[identifier]["probability_planned"]) >= threshold
            combined[identifier] = planned[identifier] if use_planned else direct[identifier]
        result[f"{family}_b98"] = combined
    return result


def old_metric(rows: dict, judge_counts: tuple) -> dict:
    if len(rows) != 1514:
        raise RuntimeError(len(rows))
    identifiers = set(rows)
    return {
        "questions": 1514,
        "exact_count": sum(project_exact(rows[i]["answer"], rows[i]["reference_answer"]) for i in identifiers),
        "word_f1_sum": sum(project_word_f1(rows[i]["answer"], rows[i]["reference_answer"]) for i in identifiers),
        "official_literal_word_f1_sum": sum(word_f1(rows[i]["answer"], str(rows[i]["reference_answer"])) for i in identifiers),
        "strict_count": judge_counts[0], "factual_count": judge_counts[1], "complete_count": judge_counts[2],
    }


def add(left: dict, right: dict) -> dict:
    return {key: left[key] + right[key] for key in ("questions", "exact_count", "word_f1_sum", "official_literal_word_f1_sum", "strict_count", "factual_count", "complete_count")}


def cells(value: dict) -> list[str]:
    count = value["questions"]
    return [
        f'{100 * value["exact_count"] / count:.2f}% ({value["exact_count"]})',
        f'{100 * value["word_f1_sum"] / count:.2f}%',
        f'{100 * value["official_literal_word_f1_sum"] / count:.2f}%',
        f'{100 * value["strict_count"] / count:.2f}% ({value["strict_count"]})',
        f'{100 * value["factual_count"] / count:.2f}% ({value["factual_count"]})',
        f'{100 * value["complete_count"] / count:.2f}% ({value["complete_count"]})',
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    missing = {}
    for arm in ARMS:
        missing[arm] = metrics(
            records(prediction_path(args.experiment, arm)),
            judgments(args.experiment / "evaluation/judgments" / arm),
        )
    originals = old_rows(args.project)
    old = {arm: old_metric(originals[arm], OLD_JUDGE[arm]) for arm in ARMS}
    full = {arm: add(old[arm], missing[arm]) for arm in ARMS}
    routes = {
        family: json.loads((args.experiment / f"evaluation/arms/{family}_ROUTES.json").read_text())
        for family in ("q3", "q35")
    }
    result = {
        "status": "PASS", "benchmark": "VisDoMBench", "questions": 2271,
        "primary_metric": "project_multi_reference_word_f1", "official_literal_metric": "VisDoM_eval.py_word_f1",
        "judge": "Qwen3.5-27B",
        "official_repo_commit": "2d809ac87360d54b0765e9be1cab75808d37642a",
        "old1514": old, "missing757": missing, "full2271": full, "b98_missing757_routes": routes,
    }
    (args.experiment / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# Full VisDoMBench evaluation (2,271 questions)", "",
        "Official visual retrieval: ColQwen2-v0.1, top five pages. `Word F1` uses the project's multi-reference normalization for continuity with prior tables; `Official literal F1` exactly reproduces VisDoM's released `eval.py`. The frozen Qwen3.5-27B rubric additionally reports strict correctness, factual correctness, and completeness.", "",
    ]
    for title, values in (("Complete 2,271-question benchmark", full), ("Newly evaluated FeTaTab + SciGraphQA subset (757)", missing)):
        lines += [f"## {title}", "", "| Family | System | EM | Word F1 | Official literal F1 | Strict | Factual | Complete |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for family, display in (("q3", "Qwen3-2B"), ("q35", "Qwen3.5-2B")):
            for kind in ("base", "prompt_b82", "b47", "trained_b82", "b98"):
                row = values[f"{family}_{kind}"]
                lines.append("| " + " | ".join((display, LABELS[kind], *cells(row))) + " |")
        lines.append("")
    lines += ["## B98 routing on the new 757 questions", "", "| Family | B82 | B47 | Frozen threshold |", "|---|---:|---:|---:|"]
    for family, display in (("q3", "Qwen3-2B"), ("q35", "Qwen3.5-2B")):
        row = routes[family]
        lines.append(f'| {display} | {row["b82_routes"]} | {row["b47_routes"]} | {row["threshold"]:.8f} |')
    lines += ["", "No VisDoMBench evaluation record or evaluation judgment was used to train or calibrate B98."]
    markdown = "\n".join(lines) + "\n"
    (args.experiment / "RESULTS.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
