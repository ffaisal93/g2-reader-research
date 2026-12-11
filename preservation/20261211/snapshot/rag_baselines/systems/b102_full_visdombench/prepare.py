#!/usr/bin/env python3
"""Prepare the two VisDoMBench splits missing from the frozen 1,514 suite."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import pathlib
import subprocess


SPLITS = {
    "feta_tab": ("feta_tab/feta_tab.csv", "feta_tab/docs"),
    "scigraphqa": ("scigraphvqa/scigraphqa.csv", "scigraphvqa/docs"),
}


def page_count(path: pathlib.Path) -> int:
    result = subprocess.run(
        ["pdfinfo", str(path)], check=True, capture_output=True, text=True
    )
    for line in result.stdout.splitlines():
        if line.startswith("Pages:"):
            return int(line.split(":", 1)[1].strip())
    raise RuntimeError(f"No page count in pdfinfo output for {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--render-shards", type=int, default=24)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    pdfs: dict[tuple[str, str], pathlib.Path] = {}

    for dataset, (csv_rel, docs_rel) in SPLITS.items():
        csv_path = args.official / csv_rel
        docs_root = args.official / docs_rel
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            raw_id = str(row["q_id"])
            question_id = raw_id if raw_id.startswith("scgqa_") else f"{dataset}_{raw_id}"
            documents = ast.literal_eval(row["documents"])
            records.append(
                {
                    "question_id": question_id,
                    "dataset": dataset,
                    "question": row["question"],
                    "reference_answer": row["answer"],
                    "target_document": pathlib.Path(row["doc_path"]).stem,
                    "candidate_documents": [pathlib.Path(x).stem for x in documents],
                    "source_q_id": raw_id,
                }
            )
            for document in documents:
                stem = pathlib.Path(document).stem
                pdfs[(dataset, stem)] = docs_root / document

    expected = {"feta_tab": 350, "scigraphqa": 407}
    observed = {name: sum(r["dataset"] == name for r in records) for name in expected}
    if observed != expected:
        raise RuntimeError(f"Unexpected question counts: {observed}")

    missing = [str(path) for path in pdfs.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} PDFs; first={missing[0]}")

    with (args.output / "source_questions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    pdf_records = []
    for (dataset, stem), path in sorted(pdfs.items()):
        pdf_records.append(
            {
                "dataset": dataset,
                "document": stem,
                "pdf_path": str(path.resolve()),
                "pages": page_count(path),
            }
        )

    # Greedy longest-processing-time assignment balances pathological long PDFs.
    loads = [0] * args.render_shards
    bins: list[list[dict]] = [[] for _ in range(args.render_shards)]
    for record in sorted(pdf_records, key=lambda item: (-item["pages"], item["pdf_path"])):
        shard = min(range(args.render_shards), key=lambda idx: (loads[idx], idx))
        record["render_shard"] = shard
        bins[shard].append(record)
        loads[shard] += record["pages"]

    with (args.output / "pdf_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for record in sorted(pdf_records, key=lambda item: (item["dataset"], item["document"])):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "status": "PREPARED",
        "questions": len(records),
        "questions_by_dataset": observed,
        "candidate_pdfs": len(pdf_records),
        "pages": sum(x["pages"] for x in pdf_records),
        "render_shards": args.render_shards,
        "render_page_load_range": [min(loads), max(loads)],
    }
    (args.output / "PREPARE_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
