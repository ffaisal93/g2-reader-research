#!/usr/bin/env python3
"""Build answer SFT records from independently audited visual/text evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


SYSTEM = (
    "Answer the question using only the two supplied evidence reports: one produced from "
    "document-page images and one produced from retrieved text chunks. Select the relevant "
    "facts, reconcile conflicts, and perform any required comparison, counting, arithmetic, "
    "or multi-step reasoning. Do not assume either report is correct merely because of its "
    "modality. If the reports are insufficient, say that the answer cannot be determined. "
    "Answer every requested part once and return only the concise final answer."
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def assistant_text(row: dict[str, Any]) -> str:
    return "\n".join(
        part.get("text", "")
        for part in row["messages"][2].get("content", [])
        if part.get("type") == "text"
    ).strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visual", type=Path, required=True)
    parser.add_argument("--text-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    visual: dict[str, tuple[str, str]] = {}
    for split in ("train", "validation"):
        for row in read_jsonl(args.visual / f"{split}.jsonl"):
            visual[row["family_id"]] = (split, assistant_text(row))

    source_rows = read_jsonl(args.text_records)
    audit: dict[str, Any] = {
        "status": "PASS",
        "system": SYSTEM,
        "source_text_records": len(source_rows),
        "paired_records": 0,
        "excluded": Counter(),
        "splits": {},
    }
    outputs: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for row in source_rows:
        family_id = row["family_id"]
        if row.get("audit_verdict") != "PASS":
            audit["excluded"]["text_audit_not_pass"] += 1
            continue
        if row.get("visual_label_status") != "final_audited" or family_id not in visual:
            audit["excluded"]["no_final_audited_visual_pair"] += 1
            continue
        visual_split, visual_evidence = visual[family_id]
        if visual_split != row["split"]:
            raise ValueError(f"split mismatch for {family_id}")
        question = str(row.get("question", "")).strip()
        text_evidence = str(row.get("final_evidence_description", "")).strip()
        answer = row.get("reference_answer")
        if isinstance(answer, (dict, list)):
            answer = json.dumps(answer, ensure_ascii=False)
        answer = str(answer or "").strip()
        if not question or not visual_evidence or not text_evidence or not answer:
            audit["excluded"]["missing_required_field"] += 1
            continue
        user = (
            f"Question: {question}\n\n"
            f"Visual-route evidence:\n{visual_evidence}\n\n"
            f"Text-route evidence:\n{text_evidence}"
        )
        outputs[visual_split].append(
            {
                "family_id": f"{family_id}::fusion_answer",
                "source_family_id": family_id,
                "dataset": row["dataset"],
                "split": visual_split,
                "mode": "fusion_answer",
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": [{"type": "text", "text": user}]},
                    {"role": "assistant", "content": [{"type": "text", "text": answer}]},
                ],
            }
        )

    audit["excluded"] = dict(sorted(audit["excluded"].items()))
    audit["paired_records"] = sum(map(len, outputs.values()))
    split_ids: dict[str, set[str]] = {}
    for split, rows in outputs.items():
        ids = [row["source_family_id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate source family in {split}")
        split_ids[split] = set(ids)
        path = args.output / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        audit["splits"][split] = {
            "records": len(rows),
            "by_dataset": dict(sorted(Counter(row["dataset"] for row in rows).items())),
            "sha256": sha256(path),
        }
    overlap = split_ids["train"] & split_ids["validation"]
    audit["source_family_train_validation_overlap"] = len(overlap)
    if overlap:
        raise ValueError(f"train/validation overlap: {len(overlap)}")
    (args.output / "AUDIT.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
