#!/usr/bin/env python3
"""Build a document-separated B81 pilot from audited visual grounding data."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


DATASETS = ("fetaqa", "qasper", "scigraphqa", "slidevqa", "spiqa")
TARGETS = {"train": 60, "validation": 10, "evaluation": 20}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def assistant_text(row: dict) -> str:
    return row["messages"][-1]["content"][0]["text"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=81)
    args = parser.parse_args()
    project = args.project.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    source_manifest = project / "sft_1000_v2/manifest.jsonl"
    audited_paths = [
        project / "b75_qwen3vl32b_evidence_teacher_v1/sft_final_audited/train.jsonl",
        project / "b75_qwen3vl32b_evidence_teacher_v1/sft_final_audited/validation.jsonl",
    ]
    eval_path = project / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/data/complete1514/diagnostic.jsonl"
    source = {row["family_id"]: row for row in load_jsonl(source_manifest)}
    audited = {}
    for path in audited_paths:
        for row in load_jsonl(path):
            audited[row["family_id"]] = row

    # Exclude any training source document that appears anywhere in the frozen
    # evaluation candidates. This is deliberately conservative about distractors.
    eval_docs: dict[str, set[str]] = defaultdict(set)
    for row in load_jsonl(eval_path):
        for image in row["image_paths"]:
            eval_docs[row["dataset"]].add(Path(image).parent.name)

    records = []
    excluded = []
    for family_id, sft in sorted(audited.items()):
        base = source[family_id]
        dataset = base["dataset"]
        document_id = base["document_id"]
        overlap = document_id in eval_docs.get(dataset, set())
        if overlap:
            excluded.append({"family_id": family_id, "dataset": dataset, "document_id": document_id})
            continue
        images = []
        for original in base["image_paths"]:
            local = project / "sft_1000_v2/assets" / dataset / Path(original).name
            if not local.is_file():
                raise FileNotFoundError(local)
            images.append({"path": str(local), "sha256": sha256(local)})
        relevant = [int(index) for index in base.get("relevant_positions", [])]
        if not relevant or any(index < 0 or index >= len(images) for index in relevant):
            raise ValueError(f"invalid relevant positions for {family_id}: {relevant}")
        records.append({
            "id": family_id,
            "dataset": dataset,
            "document_id": document_id,
            "source_split": base["split"],
            "question": base["question"],
            "candidate_pages": [
                {"id": f"image_{index + 1}", **image} for index, image in enumerate(images)
            ],
            "relevant_page_ids": [f"image_{index + 1}" for index in relevant],
            "source_evidence": base.get("source_evidence", ""),
            "audited_evidence": assistant_text(sft),
            "reference_answer": base["answer"],
            "selection_category": base.get("selection_category"),
            "metadata": base.get("metadata", {}),
            "status": "SUPPORTED",
        })

    by_dataset_doc: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in records:
        by_dataset_doc[row["dataset"]][row["document_id"]].append(row)
    split_rows: dict[str, list[dict]] = {name: [] for name in TARGETS}
    split_docs: dict[str, set[tuple[str, str]]] = {name: set() for name in TARGETS}
    rng = random.Random(args.seed)
    for dataset in DATASETS:
        groups = list(by_dataset_doc[dataset].items())
        rng.shuffle(groups)
        cursor = 0
        for split, target in TARGETS.items():
            count = 0
            while cursor < len(groups) and count < target:
                document_id, group = groups[cursor]
                cursor += 1
                if count + len(group) > target and count:
                    # Defer an oversized group while exact-sized singleton groups
                    # remain. All related questions still stay together.
                    groups.append((document_id, group))
                    continue
                for row in group:
                    row = dict(row)
                    row["pilot_split"] = split
                    split_rows[split].append(row)
                split_docs[split].add((dataset, document_id))
                count += len(group)
            if count != target:
                raise RuntimeError(f"could not allocate {dataset} {split}: {count}/{target}")

    if any(split_docs[a] & split_docs[b] for a in TARGETS for b in TARGETS if a < b):
        raise RuntimeError("document leakage across pilot splits")
    hashes = {}
    for split, rows in split_rows.items():
        path = output / f"{split}.jsonl"
        with path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        hashes[path.name] = sha256(path)
    excluded_path = output / "excluded_eval_overlap.jsonl"
    with excluded_path.open("w") as stream:
        for row in excluded:
            stream.write(json.dumps(row) + "\n")
    report = {
        "status": "PASS",
        "seed": args.seed,
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256(source_manifest),
        "audited_available": len(audited),
        "eligible_after_eval_exclusion": len(records),
        "excluded_eval_document_overlap": len(excluded),
        "split_counts": {split: len(rows) for split, rows in split_rows.items()},
        "split_dataset_counts": {
            split: dict(Counter(row["dataset"] for row in rows)) for split, rows in split_rows.items()
        },
        "split_document_counts": {split: len(docs) for split, docs in split_docs.items()},
        "document_overlap": {
            f"{a}__{b}": len(split_docs[a] & split_docs[b])
            for a in TARGETS for b in TARGETS if a < b
        },
        "sha256": hashes,
    }
    (output / "MANIFEST.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
