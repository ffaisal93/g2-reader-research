#!/usr/bin/env python3
"""Resolve the three B87 split-panel cases without altering the saved vote evidence."""

import argparse
import json
from pathlib import Path


DECISIONS = {
    "paper_tab_323e100a6c92d3fe503f7a93b96d821408f92109": {
        "answer_cardinality": "pair",
        "required_answer_count": 2,
        "rationale": "The requested answer contains exactly the two cited references.",
    },
    "spiqa_159": {
        "terminal_operation": "mixed",
        "rationale": "The question requests a trend comparison and verification of an accuracy advantage.",
    },
    "spiqa_56": {
        "answer_cardinality": "multiple",
        "required_answer_count": 3,
        "rationale": "The question requests effects on redundancy, effects on deficiency, and the block-difference explanation.",
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()

    source = args.results / "taxonomy.jsonl"
    unresolved_source = args.results / "NEEDS_ADJUDICATION.jsonl"
    unresolved = {
        json.loads(line)["question_id"]
        for line in unresolved_source.open()
        if line.strip()
    }
    if unresolved != set(DECISIONS):
        raise SystemExit(f"unexpected unresolved IDs: {sorted(unresolved)}")

    rows = [json.loads(line) for line in source.open() if line.strip()]
    audit = []
    for row in rows:
        qid = row["question_id"]
        if qid not in DECISIONS:
            continue
        decision = DECISIONS[qid]
        before = {
            "answer_cardinality": row.get("answer_cardinality"),
            "required_answer_count": row.get("required_answer_count"),
            "terminal_operation": row.get("terminal_operation"),
            "needs_adjudication": row.get("needs_adjudication"),
        }
        for key in ("answer_cardinality", "required_answer_count", "terminal_operation"):
            if key in decision:
                row[key] = decision[key]
        row["needs_adjudication"] = False
        row["adjudication"] = {
            "method": "taxonomy_rule_application_after_split_panel",
            "rationale": decision["rationale"],
        }
        audit.append({
            "question_id": qid,
            "before": before,
            "decision": decision,
            "votes": row["votes"],
        })

    if len(rows) != 1514 or len(audit) != 3 or any(r["needs_adjudication"] for r in rows):
        raise SystemExit("finalization completeness check failed")

    final_path = args.results / "taxonomy_final.jsonl"
    final_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    (args.results / "ADJUDICATION.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in audit)
    )

    summary = json.loads((args.results / "SUMMARY.json").read_text())
    summary["status"] = "PASS"
    summary["unresolved_questions"] = 0
    summary["adjudicated_questions"] = 3
    summary["counts"]["cardinality"]["pair"] += 1
    summary["counts"]["cardinality"]["multiple"] += 1
    summary["counts"]["operation"]["mixed"] += 1
    (args.results / "SUMMARY.final.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps({"status": "PASS", "records": len(rows), "adjudicated": len(audit)}))


if __name__ == "__main__":
    main()
