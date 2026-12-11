#!/usr/bin/env python3
"""Assemble prompt-role systems routed only by the B88 taxonomy classifier."""

import glob
import json
import ast
import re
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
ROOT = PROJECT / "experiments/b90_prompt_taxonomy_router"
EVAL = PROJECT / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation"
B85 = PROJECT / "experiments/b85_b82_qwen3_qwen35_comparison/evaluation"
B88 = PROJECT / "experiments/b88_taxonomy_router/results"


def _references(value):
    if isinstance(value, list):
        out = []
        for item in value:
            out.append(str(item.get("answer", "")) if isinstance(item, dict) else str(item))
        return [x for x in out if x]
    if isinstance(value, dict):
        return [str(value.get("answer", ""))]
    text = str(value or "").strip()
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return [text]
    if parsed == value:
        return [text]
    return _references(parsed)


def normalize_answer(value):
    def normalize_one(text):
        text = str(text).lower()
        text = "".join(" " if char in string.punctuation else char for char in text)
        text = re.sub(r"\b(a|an|the)\b", " ", text)
        return " ".join(text.split())
    refs = _references(value)
    return normalize_one(refs[0] if refs else "")


def _f1(candidate, reference):
    predicted = normalize_answer(candidate).split()
    gold = normalize_answer(reference).split()
    if not predicted or not gold:
        return float(predicted == gold)
    common = Counter(predicted) & Counter(gold)
    overlap = sum(common.values())
    if not overlap:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def word_f1(candidate, reference):
    refs = _references(reference)
    return max([_f1(str(candidate), ref) for ref in refs] or [0.0])


def exact_match(candidate, reference):
    normalized = normalize_answer(candidate)
    return any(normalized == normalize_answer(ref) for ref in _references(reference))


CONFIGS = {
    "qwen3_2b": {
        "direct_records": EVAL / "complete1514/qwen3vl2b_base_visual/records",
        "direct_judgments": EVAL / "semantic_qwen3vl2b_base_visual/records",
        "prompt_records": B85 / "prompt_qwen3_b82/records",
        "prompt_judgments": B85 / "prompt_qwen3_b82/judgments",
        "routes": B88 / "qwen3/predictions.jsonl",
    },
    "qwen35_2b": {
        "direct_records": EVAL / "complete1514/qwen35_2b_base_visual/records",
        "direct_judgments": EVAL / "semantic_qwen35_2b_base_visual/records",
        "prompt_records": B85 / "prompt_qwen35_b82/records",
        "prompt_judgments": B85 / "prompt_qwen35_b82/judgments",
        "routes": B88 / "qwen35/predictions.jsonl",
    },
}


def load_records(path):
    out = {}
    for filename in glob.glob(str(path / "*.json")):
        row = json.loads(Path(filename).read_text())
        qid = row.get("question_id", row.get("id"))
        if qid in out:
            raise RuntimeError(f"duplicate record {qid} in {path}")
        out[qid] = row
    return out


def load_judgments(path):
    out = {}
    for filename in glob.glob(str(path / "*.json")):
        row = json.loads(Path(filename).read_text())
        qid = row["question_id"]
        if qid in out:
            raise RuntimeError(f"duplicate judgment {qid} in {path}")
        out[qid] = row
    return out


def load_routes(path):
    out = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            qid = row["question_id"]
            if qid in out:
                raise RuntimeError(f"duplicate route {qid} in {path}")
            out[qid] = row
    return out


def summarize(rows):
    def one(group):
        n = len(group)
        em = sum(exact_match(x["answer"], x["reference_answer"]) for x in group)
        f1 = sum(word_f1(x["answer"], x["reference_answer"]) for x in group)
        strict = sum(x["judge"]["correct"] for x in group)
        factual = sum(x["judge"]["factually_correct"] for x in group)
        complete = sum(x["judge"]["complete"] for x in group)
        return {
            "records": n,
            "exact_match_count": em,
            "exact_match_rate": em / n,
            "word_f1": f1 / n,
            "strict_count": strict,
            "strict_rate": strict / n,
            "factual_count": factual,
            "factual_rate": factual / n,
            "complete_count": complete,
            "complete_rate": complete / n,
        }

    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"]].append(row)
    result = one(rows)
    result["by_dataset"] = {name: one(group) for name, group in sorted(groups.items())}
    return result


def build_family(name, cfg):
    direct_records = load_records(cfg["direct_records"])
    direct_judgments = load_judgments(cfg["direct_judgments"])
    prompt_records = load_records(cfg["prompt_records"])
    prompt_judgments = load_judgments(cfg["prompt_judgments"])
    routes = load_routes(cfg["routes"])
    ids = set(direct_records)
    sources = [direct_judgments, prompt_records, prompt_judgments, routes]
    if len(ids) != 1514 or any(set(source) != ids for source in sources):
        raise RuntimeError(f"incomplete or misaligned inputs for {name}")

    assembled = []
    for qid in sorted(ids):
        use_prompt = bool(routes[qid]["derived_specialist_eligible"])
        record = prompt_records[qid] if use_prompt else direct_records[qid]
        judgment = prompt_judgments[qid] if use_prompt else direct_judgments[qid]
        assembled.append(
            {
                "question_id": qid,
                "dataset": record["dataset"],
                "question": record["question"],
                "reference_answer": record["reference_answer"],
                "answer": record["answer"],
                "selected_route": "prompt_roles" if use_prompt else "direct",
                "taxonomy": {
                    "planning_structure": routes[qid]["planning_structure"],
                    "answer_cardinality": routes[qid]["answer_cardinality"],
                    "terminal_operation": routes[qid]["terminal_operation"],
                    "derived_specialist_eligible": use_prompt,
                },
                "judge": judgment["judge"],
                "source_record": str(
                    cfg["prompt_records"] if use_prompt else cfg["direct_records"]
                ),
                "source_judgment": str(
                    cfg["prompt_judgments"] if use_prompt else cfg["direct_judgments"]
                ),
            }
        )

    route_counts = Counter(x["selected_route"] for x in assembled)
    summary = summarize(assembled)
    summary["route_counts"] = dict(route_counts)
    return assembled, summary


def pct(value):
    return f"{100 * value:.2f}%"


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "PASS",
        "suite": "complete1514",
        "judge": "Qwen3.5-27B",
        "router": "B88 predicted taxonomy; derived_specialist_eligible",
        "output_guard": False,
        "adapters_used": False,
        "branches": {
            "direct": "unadapted visual base-model answer",
            "prompt_roles": "unadapted model running B82/B83 search-locate-ground-solve prompts",
        },
        "systems": {},
    }
    for name, cfg in CONFIGS.items():
        rows, summary = build_family(name, cfg)
        result["systems"][name] = summary
        with (ROOT / f"{name}_records.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    (ROOT / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# Prompt-role systems with the B88 taxonomy classifier",
        "",
        "The taxonomy classifier replaces the B83 guard. It chooses between the direct",
        "unadapted-model answer and the prompt-only modular role answer. No adapters and no",
        "B83 output guard are used. Existing independently judged branch outputs are reused.",
        "",
        "| Model | Prompt-role routes | EM | Word F1 | Strict | Factual | Complete |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, value in result["systems"].items():
        lines.append(
            f"| {name} | {value['route_counts']['prompt_roles']} | "
            f"{pct(value['exact_match_rate'])} ({value['exact_match_count']}) | "
            f"{pct(value['word_f1'])} | "
            f"{pct(value['strict_rate'])} ({value['strict_count']}) | "
            f"{pct(value['factual_rate'])} ({value['factual_count']}) | "
            f"{pct(value['complete_rate'])} ({value['complete_count']}) |"
        )
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
