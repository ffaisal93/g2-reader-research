#!/usr/bin/env python3
"""Summarize the full B116 run against frozen base and prompt-B82 judgments."""
import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_judgments(paths):
    out = {}
    for path in paths:
        for source in path.glob("*.json"):
            row = json.loads(source.read_text())
            out[row["question_id"]] = row
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", nargs="+", type=Path, required=True)
    p.add_argument("--prompt", nargs="+", type=Path, required=True)
    p.add_argument("--candidate", nargs="+", type=Path, required=True)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--old-diagnostic", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    systems = {"base": load_judgments(a.base), "prompt_b82": load_judgments(a.prompt),
               "b116": load_judgments(a.candidate)}
    ids = set.intersection(*(set(value) for value in systems.values()))
    old_ids = set()
    with a.old_diagnostic.open() as source:
        for line in source:
            row = json.loads(line); old_ids.add(row.get("question_id", row.get("id")))
    scopes = {"full2271": ids, "original1514": ids & old_ids, "new757": ids - old_ids}
    for dataset in sorted({systems["base"][qid]["dataset"] for qid in ids}):
        scopes[dataset] = {qid for qid in ids if systems["base"][qid]["dataset"] == dataset}
    result = {"coverage": {name: len(value) for name, value in systems.items()}, "scopes": {}}
    for scope, members in scopes.items():
        result["scopes"][scope] = {"n": len(members)}
        for name, values in systems.items():
            result["scopes"][scope][name] = {}
            for metric in ("correct", "factually_correct", "complete"):
                count = sum(values[qid]["judge"][metric] for qid in members)
                result["scopes"][scope][name][metric] = {"count": count,
                    "percent": round(100 * count / len(members), 2) if members else 0}
    for opponent in ("base", "prompt_b82"):
        pair = {}
        for metric in ("correct", "factually_correct", "complete"):
            repair = sum(systems["b116"][q]["judge"][metric] and not systems[opponent][q]["judge"][metric] for q in ids)
            harm = sum(systems[opponent][q]["judge"][metric] and not systems["b116"][q]["judge"][metric] for q in ids)
            pair[metric] = {"repairs": repair, "harms": harm, "net": repair-harm}
        result["b116_vs_" + opponent] = pair
    records = [json.loads(source.read_text()) for source in a.records.glob("*.json")]
    result["generation"] = {
        "records": len(records),
        "finish_reasons": Counter(row["generation"]["simple_preserving_solve"].get("finish_reason") for row in records),
        "answers_three_words_or_less": sum(len(row["answer"].split()) <= 3 for row in records),
        "answers_with_outer_square_brackets": sum(row["answer"].strip().startswith("[") and row["answer"].strip().endswith("]") for row in records),
    }
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
