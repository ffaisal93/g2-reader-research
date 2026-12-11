#!/usr/bin/env python3
"""Build leakage-free candidate-selection SFT data from training-side outcomes."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


SYSTEM = """You select the better answer to a document question. Compare every requested answer part.
The planned evidence note is untrusted and may be incomplete or wrong. Prefer the candidate that is
factually correct, complete, directly responsive, and concise. Return exactly A or B."""


def load_jsons(roots: list[Path]) -> dict[str, dict]:
    rows = {}
    for root in roots:
        for name in glob.glob(str(root / "*.json")):
            row = json.loads(Path(name).read_text())
            rows[row["id"]] = row
    return rows


def load_jsonl(paths: list[Path]) -> dict[str, dict]:
    rows = {}
    for path in paths:
        for line in path.open():
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


def preference(pair: dict | None, teacher: dict, family: str) -> tuple[str, str, int]:
    """Return route, source, and replication weight using training labels only."""
    if pair is not None:
        direct = pair["b47"]["judge"]
        planned = pair["b82"]["judge"]
        for metric, weight in (("correct", 6), ("factually_correct", 4), ("complete", 3)):
            left, right = bool(direct[metric]), bool(planned[metric])
            if left != right:
                return ("direct" if left else "planned"), f"training_{metric}", weight
    choice = teacher["arbiter"]["choice"]
    confidence = float(teacher["arbiter"].get("confidence", 0))
    default = "direct" if family == "qwen3" else "planned"
    if choice not in {"direct", "planned"}:
        choice = default
    weight = 2 if choice != default and confidence >= 0.7 else 1
    return choice, "reference_free_teacher_tie_break", weight


def taxonomy_text(teacher: dict) -> str:
    return json.dumps({key: value.get("label") for key, value in teacher["taxonomy"].items()},
                      ensure_ascii=False, sort_keys=True)


def prompt(row: dict, teacher: dict, swap: bool) -> tuple[str, str]:
    direct = str(row.get("direct_answer_draft", "")).strip()
    planned = str(row.get("answer", "")).strip()
    candidates = [("direct", direct), ("planned", planned)]
    if swap:
        candidates.reverse()
    blocks = []
    target = None
    for letter, (origin, answer) in zip(("A", "B"), candidates):
        blocks.append(f"CANDIDATE {letter} ({origin}):\n{answer}")
        if origin == row["preferred_route"]:
            target = letter
    user = (
        f"MODEL FAMILY: {teacher['family']}\n"
        f"QUESTION TAXONOMY: {taxonomy_text(teacher)}\n\n"
        f"QUESTION:\n{row['question']}\n\n"
        + "\n\n".join(blocks)
        + f"\n\nUNTRUSTED PLANNED EVIDENCE:\n{row.get('evidence', '')}"
        + f"\n\nPLANNED LOCATION NOTE:\n{row.get('locate', '')}"
        + "\n\nWhich candidate is better? Return exactly A or B."
    )
    return user, target


def group_split(rows: list[dict], validation_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    target = round(len(rows) * validation_fraction)
    best = None
    keys = list(groups)
    for attempt in range(1000):
        rng = random.Random(seed + attempt)
        rng.shuffle(keys)
        chosen, count = set(), 0
        for key in keys:
            if count >= target:
                break
            chosen.add(key)
            count += len(groups[key])
        validation = [row for row in rows if row["group"] in chosen]
        train = [row for row in rows if row["group"] not in chosen]
        labels = Counter(row["preferred_route"] for row in validation)
        if min(labels.values(), default=0) == 0:
            continue
        desired = Counter(row["preferred_route"] for row in rows)
        error = abs(len(validation) - target)
        for label in desired:
            error += abs(labels[label] / len(validation) - desired[label] / len(rows)) * len(rows)
        candidate = (error, train, validation)
        if best is None or candidate[0] < best[0]:
            best = candidate
    if best is None:
        raise RuntimeError("could not construct grouped validation split")
    return best[1], best[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("qwen3", "qwen35"), required=True)
    ap.add_argument("--metadata", type=Path, action="append", required=True)
    ap.add_argument("--traces", type=Path, action="append", required=True)
    ap.add_argument("--pairs", type=Path, action="append", required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--validation-fraction", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=94017)
    args = ap.parse_args()

    metadata = load_jsonl(args.metadata)
    traces = load_jsons(args.traces)
    pairs = load_jsons(args.pairs)
    teachers = load_jsons([args.teacher])
    aligned = sorted(set(metadata) & set(traces) & set(teachers))
    base = []
    for identifier in aligned:
        trace, meta, teacher = traces[identifier], metadata[identifier], teachers[identifier]
        route, source, weight = preference(pairs.get(identifier), teacher, args.family)
        base.append({
            **trace,
            "id": identifier,
            "group": str(meta.get("document_id") or meta.get("family_id") or identifier),
            "preferred_route": route,
            "label_source": source,
            "replication_weight": weight,
            "teacher": teacher,
        })
    train_base, validation_base = group_split(base, args.validation_fraction, args.seed)

    def render(rows: list[dict], training: bool) -> list[dict]:
        rendered = []
        for row in rows:
            copies = row["replication_weight"] if training else 1
            for copy in range(copies):
                for swap in (False, True):
                    user, target = prompt(row, row["teacher"], swap)
                    rendered.append({
                        "id": row["id"], "group": row["group"], "swap": swap,
                        "preferred_route": row["preferred_route"],
                        "label_source": row["label_source"],
                        "messages": [
                            {"role": "system", "content": SYSTEM},
                            {"role": "user", "content": user},
                            {"role": "assistant", "content": target},
                        ],
                    })
        random.Random(args.seed + int(training)).shuffle(rendered)
        return rendered

    train, validation = render(train_base, True), render(validation_base, False)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("validation", validation)):
        with (args.output / f"{name}.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "status": "PASS", "family": args.family, "aligned_base_records": len(base),
        "train_base_records": len(train_base), "validation_base_records": len(validation_base),
        "rendered_train_records": len(train), "rendered_validation_records": len(validation),
        "base_route_counts": dict(Counter(row["preferred_route"] for row in base)),
        "base_label_sources": dict(Counter(row["label_source"] for row in base)),
        "train_document_groups": len({row["group"] for row in train_base}),
        "validation_document_groups": len({row["group"] for row in validation_base}),
        "group_overlap": len({row["group"] for row in train_base} & {row["group"] for row in validation_base}),
    }
    raw = json.dumps(report, sort_keys=True).encode()
    report["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    (args.output / "MANIFEST.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
