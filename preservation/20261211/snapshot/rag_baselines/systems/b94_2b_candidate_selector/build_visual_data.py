#!/usr/bin/env python3
"""Build document-disjoint visual candidate-selection data from B90 records."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from build_data import SYSTEM


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def jsons(path: Path) -> dict[str, dict]:
    rows = {}
    for item in path.glob("*.json"):
        row = json.loads(item.read_text())
        rows[row["id"]] = row
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("qwen3", "qwen35"), required=True)
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=97017)
    args = ap.parse_args()
    metadata = {row["id"]: row for row in jsonl(args.metadata)}
    candidates, labels = jsons(args.candidates), jsons(args.labels)
    identifiers = sorted(set(metadata) & set(candidates) & set(labels))
    default = "direct" if args.family == "qwen3" else "planned"
    train, validation = [], []
    for identifier in identifiers:
        meta, trace, label = metadata[identifier], candidates[identifier], labels[identifier]
        group = str(meta.get("document_id") or identifier)
        is_validation = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100 < 18
        preferred = label["label"]["choice"]
        copies = 1 if is_validation else (3 if preferred != default else 1)
        taxonomy = json.dumps({key: meta[key] for key in
                               ("planning_structure", "answer_cardinality", "terminal_operation", "question_form")},
                              sort_keys=True)
        for copy in range(copies):
            for swap in (False, True):
                ordered = [("direct", str(trace.get("direct_answer_draft", "")).strip()),
                           ("planned", str(trace.get("answer", "")).strip())]
                if swap:
                    ordered.reverse()
                blocks, target = [], None
                for letter, (origin, answer) in zip(("A", "B"), ordered):
                    blocks.append(f"CANDIDATE {letter} ({origin}):\n{answer}")
                    if origin == preferred:
                        target = letter
                question = (f"MODEL FAMILY: {args.family}\nQUESTION TAXONOMY: {taxonomy}\n\n"
                            f"QUESTION:\n{trace['question']}\n\n" + "\n\n".join(blocks) +
                            f"\n\nUNTRUSTED PLANNED EVIDENCE:\n{trace.get('evidence', '')}\n\n"
                            f"PLANNED LOCATION NOTE:\n{trace.get('locate', '')}\n\n"
                            "Inspect the supplied pages. Which candidate is better? Return exactly A or B.")
                row = {"id": identifier, "group": group, "swap": swap,
                       "preferred_route": preferred, "label_source": "balanced_27b_reference_teacher",
                       "pages": meta["candidate_pages"],
                       "messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": question},
                                    {"role": "assistant", "content": target}]}
                (validation if is_validation else train).append(row)
    random.Random(args.seed).shuffle(train)
    random.Random(args.seed + 1).shuffle(validation)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("validation", validation)):
        with (args.output / f"{name}.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {"status": "PASS", "family": args.family, "aligned": len(identifiers),
                "train_records": len(train), "validation_records": len(validation),
                "route_counts": dict(Counter(labels[i]["label"]["choice"] for i in identifiers)),
                "group_overlap": len({r["group"] for r in train} & {r["group"] for r in validation})}
    (args.output / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
