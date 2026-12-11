#!/usr/bin/env python3
"""Merge five taxonomy votes and derive the frozen specialist-eligibility target."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


KEY = {"planning": "planning_structure", "cardinality": "answer_cardinality", "operation": "terminal_operation"}
YES_NO = re.compile(r"^(is|are|does|do|did|was|were|can|could|has|have|had)\b", re.I)
WH = re.compile(r"^(what|which|who|whom|whose|where|when|why|how)\b", re.I)
IMPERATIVE = re.compile(r"^(list|identify|calculate|compare|determine|find|name|explain)\b", re.I)


def majority(values: list) -> tuple[object | None, int]:
    value, count = Counter(values).most_common(1)[0]
    return (value if count >= 3 else None), count


def planning_consensus(values: list) -> tuple[str, int, bool]:
    label, count = majority(values)
    if label is not None:
        return label, count, False
    counts = Counter(values)
    best = max(counts.values())
    priority = ("compositional", "bridge", "parallel", "single_hop")
    # The frozen taxonomy explicitly defines this priority for ambiguous cases.
    return next(x for x in priority if counts[x] == best), best, True


def form(question: str) -> str:
    q = question.strip()
    if YES_NO.search(q): return "yes_no_question"
    if WH.search(q): return "wh_question"
    if IMPERATIVE.search(q): return "imperative"
    return "declarative_request"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--votes", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    sources = [json.loads(x) for x in args.questions.open() if x.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output, unresolved = [], []
    counts = {x: Counter() for x in (*KEY, "eligible")}
    agreements = {x: Counter() for x in KEY}
    for source in sources:
        labels, all_votes = {}, {}
        for taxonomy, key in KEY.items():
            votes = [json.loads((args.votes / taxonomy / f"run_{i}" / "records" / f"{source['question_id']}.json").read_text()) for i in range(5)]
            values = [x["annotation"][key] for x in votes]
            if taxonomy == "planning":
                labels[taxonomy], n, priority_adjudicated = planning_consensus(values)
            else:
                labels[taxonomy], n = majority(values)
            all_votes[taxonomy] = values
            agreements[taxonomy][n] += 1
        eligible = labels["operation"] in {"arithmetic", "counting_aggregation"} or (
            labels["cardinality"] == "pair" and labels["operation"] in {"mixed", "explanation"})
        row = {**source, "planning_structure": labels["planning"], "answer_cardinality": labels["cardinality"],
               "terminal_operation": labels["operation"], "question_form": form(source["question"]),
               "specialist_eligible": eligible, "votes": all_votes,
               "planning_priority_adjudicated": priority_adjudicated,
               "needs_adjudication": any(x is None for x in labels.values())}
        output.append(row)
        if row["needs_adjudication"]: unresolved.append(row)
        for k, v in labels.items(): counts[k][v] += 1
        counts["eligible"][str(eligible).lower()] += 1
    args.output.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in output))
    unresolved_path = args.output.with_name("NEEDS_ADJUDICATION.jsonl")
    unresolved_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in unresolved))
    summary = {"status": "PASS" if not unresolved else "NEEDS_ADJUDICATION", "questions": len(output),
               "unresolved": len(unresolved), "counts": {k: dict(v) for k, v in counts.items()},
               "vote_agreement": {k: dict(sorted(v.items())) for k, v in agreements.items()}}
    args.output.with_name("LABEL_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
