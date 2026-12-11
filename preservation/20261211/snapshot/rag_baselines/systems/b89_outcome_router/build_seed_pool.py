#!/usr/bin/env python3
"""Build a question-disjoint grounded router seed pool from the SFT manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from systems.b88_taxonomy_router.build_training_questions import extract, normalize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    used = set()
    packet = args.project / "training_packets/qwen35_b40_b47_replication_20261022/data"
    for stage in ("b39", "b40", "b47"):
        for line in (packet / stage / "train.jsonl").open():
            question, _ = extract(json.loads(line))
            used.add(normalize(question))
    evaluation = {normalize(json.loads(x)["question"]) for x in
                  (args.project / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/data/complete1514/diagnostic.jsonl").open()}
    # B82 was developed with a document-disjoint pilot containing train,
    # validation, and internal evaluation splits.  Exclude every pilot document
    # so router supervision measures frozen-system generalization.
    pilot_documents = set()
    pilot = args.project / "experiments/b81_agentic_2b_pilot/data/pilot"
    for split in ("train", "validation", "evaluation"):
        for line in (pilot / f"{split}.jsonl").open():
            pilot_documents.add(json.loads(line)["document_id"])
    source = args.project / "sft_1000_v2/manifest.jsonl"
    rows = []
    for line in source.open():
        row = json.loads(line)
        key = normalize(row["question"])
        if key in used or key in evaluation or row.get("document_id", row["family_id"]) in pilot_documents:
            continue
        pages = []
        for index, original in enumerate(row["image_paths"], 1):
            local = original.replace(
                "/mnt/maxtox-nfs-student/zff/generate_data/evidence_family_training/data",
                str(args.project),
            )
            if not Path(local).is_file():
                raise SystemExit(f"missing image: {local}")
            pages.append({"id": f"image_{index}", "path": local})
        qid = "b89_seed_" + hashlib.sha256(key.encode()).hexdigest()[:20]
        rows.append({
            "id": qid, "question_id": qid, "dataset": row["dataset"],
            "document_id": row.get("document_id", row["family_id"]),
            "family_id": row["family_id"], "question": row["question"],
            "reference_answer": row["answer"], "candidate_pages": pages,
            "relevant_page_ids": [f"image_{i + 1}" for i in row.get("relevant_positions", [])],
            "source": "sft_1000_v2_unused_question",
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    print(json.dumps({"records": len(rows), "used_question_overlap": 0, "evaluation_question_overlap": 0,
                      "b82_pilot_document_overlap": 0}, indent=2))


if __name__ == "__main__":
    main()
