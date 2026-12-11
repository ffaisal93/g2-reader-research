#!/usr/bin/env python3
"""Merge B86 planning with B87 cardinality/operation votes and deterministic B83 fields."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


CALCULATION_PATTERN = re.compile(
    r"\b(difference|margin|how much (?:did|does|do|more|less)|outperform|"
    r"increase|decrease|improvement|ratio|average|sum|total)\b", re.I,
)
YES_NO_PATTERN = re.compile(r"^(is|are|does|do|did|was|were|can|could|has|have|had)\b", re.I)
WH_PATTERN = re.compile(r"^(what|which|who|whom|whose|where|when|why|how)\b", re.I)
IMPERATIVE_PATTERN = re.compile(r"^(list|identify|calculate|compare|determine|find|name|explain)\b", re.I)


def majority(values: list) -> tuple[object | None, int]:
    value, count = Counter(values).most_common(1)[0]
    return (value if count >= 3 else None), count


def votes(root: Path, taxonomy: str, qid: str) -> list[dict]:
    return [json.loads((root / taxonomy / f"run_{i}" / "records" / f"{qid}.json").read_text()) for i in range(5)]


def question_form(question: str) -> str:
    value = question.strip()
    if YES_NO_PATTERN.search(value):
        return "yes_no_question"
    if WH_PATTERN.search(value):
        return "wh_question"
    if IMPERATIVE_PATTERN.search(value):
        return "imperative"
    return "declarative_request"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--planning", type=Path, required=True)
    parser.add_argument("--votes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.diagnostic.open() if line.strip()]
    planning = {json.loads(line)["question_id"]: json.loads(line) for line in args.planning.open() if line.strip()}
    args.output.mkdir(parents=True, exist_ok=True)
    results, unresolved = [], []
    summary_counts = {"planning": Counter(), "cardinality": Counter(), "operation": Counter(), "question_form": Counter()}
    agreements = {"cardinality": Counter(), "operation": Counter()}
    for source in rows:
        qid = source["question_id"]
        cv = votes(args.votes, "cardinality", qid)
        ov = votes(args.votes, "operation", qid)
        clabel, cn = majority([x["annotation"]["answer_cardinality"] for x in cv])
        olabel, on = majority([x["annotation"]["terminal_operation"] for x in ov])
        matching_counts = [x["annotation"]["required_answer_count"] for x in cv if x["annotation"]["answer_cardinality"] == clabel] if clabel else []
        count, count_n = majority(matching_counts) if matching_counts else (None, 0)
        if clabel == "single": count, count_n = 1, cn
        if clabel == "pair": count, count_n = 2, cn
        if clabel == "multiple" and count_n < 3: count = None
        qform = question_form(source["question"])
        matches = [m.group(0) for m in CALCULATION_PATTERN.finditer(source["question"])]
        yes_no = bool(YES_NO_PATTERN.search(source["question"].strip()))
        record = {
            "question_id": qid,
            "dataset": source["dataset"],
            "planning_structure": planning[qid]["planning_structure"],
            "answer_cardinality": clabel,
            "required_answer_count": count,
            "terminal_operation": olabel,
            "question_form": qform,
            "consensus": {
                "planning_source": "b86_final_consensus",
                "cardinality_votes_for_winner": cn,
                "required_answer_count_votes_for_winner": count_n,
                "terminal_operation_votes_for_winner": on,
            },
            "votes": {
                "cardinality": [x["annotation"]["answer_cardinality"] for x in cv],
                "required_answer_count": [x["annotation"]["required_answer_count"] for x in cv],
                "terminal_operation": [x["annotation"]["terminal_operation"] for x in ov],
            },
            "legacy_b83_policy": {
                "calculation_trigger": bool(matches),
                "matched_terms": matches,
                "yes_no_prefix": yes_no,
                "intended_route": "b82" if matches and not yes_no else "direct",
            },
            "needs_adjudication": clabel is None or olabel is None,
        }
        results.append(record)
        if record["needs_adjudication"]:
            unresolved.append({**record, "question": source["question"], "reference_answer": source.get("reference_answer")})
        for name, label in (("planning", record["planning_structure"]), ("cardinality", clabel), ("operation", olabel), ("question_form", qform)):
            if label is not None: summary_counts[name][label] += 1
        agreements["cardinality"][cn] += 1
        agreements["operation"][on] += 1
    (args.output / "taxonomy.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in results))
    (args.output / "NEEDS_ADJUDICATION.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in unresolved))
    summary = {
        "status": "PASS" if not unresolved else "NEEDS_ADJUDICATION",
        "questions": len(results), "unresolved_questions": len(unresolved),
        "panel_size": 5, "strict_majority_required": 3,
        "counts": {k: dict(v) for k, v in summary_counts.items()},
        "agreement": {k: {str(n): c for n, c in sorted(v.items())} for k, v in agreements.items()},
    }
    (args.output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
