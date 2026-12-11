#!/usr/bin/env python3
"""Merge independently built dataset-scope B75 text-retrieval shards."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
OUTPUT = ROOT / "b75_b5_text_records_v1"
SOURCE = ROOT / "sft_1000_v2" / "manifest.jsonl"
SHARDS = [
    OUTPUT / "shards" / "fetaqa_scigraphqa",
    OUTPUT / "shards" / "qasper",
    OUTPUT / "shards" / "slidevqa",
    OUTPUT / "shards" / "spiqa",
]


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    source_rows = read_jsonl(SOURCE)
    source_order = [row["family_id"] for row in source_rows]
    chunks = []
    chunk_embeddings = []
    records_by_id = {}
    query_by_id = {}
    shard_audits = []

    for shard in SHARDS:
        audit = json.loads((shard / "AUDIT.json").read_text(encoding="utf-8"))
        if audit["status"] != "PASS":
            raise ValueError("shard audit failed: %s" % shard)
        shard_audits.append(audit)
        shard_chunks = read_jsonl(shard / "chunks.jsonl")
        shard_chunk_embeddings = np.load(shard / "chunk_embeddings.npy")
        if len(shard_chunks) != len(shard_chunk_embeddings):
            raise ValueError("chunk embedding mismatch: %s" % shard)
        chunks.extend(shard_chunks)
        chunk_embeddings.append(shard_chunk_embeddings)

        shard_records = read_jsonl(shard / "text_manifest.jsonl")
        shard_queries = np.load(shard / "query_embeddings.npy")
        if len(shard_records) != len(shard_queries):
            raise ValueError("query embedding mismatch: %s" % shard)
        for record, embedding in zip(shard_records, shard_queries):
            family_id = record["family_id"]
            if family_id in records_by_id:
                raise ValueError("duplicate family_id: %s" % family_id)
            records_by_id[family_id] = record
            query_by_id[family_id] = embedding

    if set(records_by_id) != set(source_order):
        raise ValueError("merged records do not match source manifest")
    records = [records_by_id[family_id] for family_id in source_order]
    query_embeddings = np.stack([query_by_id[family_id] for family_id in source_order])
    chunk_embeddings = np.concatenate(chunk_embeddings, axis=0)

    chunks_path = OUTPUT / "chunks.jsonl"
    manifest_path = OUTPUT / "text_manifest.jsonl"
    chunk_embeddings_path = OUTPUT / "chunk_embeddings.npy"
    query_embeddings_path = OUTPUT / "query_embeddings.npy"
    write_jsonl(chunks_path, chunks)
    write_jsonl(manifest_path, records)
    np.save(chunk_embeddings_path, chunk_embeddings)
    np.save(query_embeddings_path, query_embeddings)

    ocr_output = OUTPUT / "ocr"
    ocr_output.mkdir(exist_ok=True)
    for shard in SHARDS:
        for source in (shard / "ocr").glob("*.json"):
            destination = ocr_output / source.name
            if destination.exists():
                if destination.read_bytes() != source.read_bytes():
                    raise ValueError("OCR cache hash collision: %s" % source.name)
            else:
                os.link(str(source), str(destination))

    datasets = sorted({row["dataset"] for row in records})
    by_dataset = {}
    for dataset in datasets:
        subset = [row for row in records if row["dataset"] == dataset]
        hits = sum(row["retrieval_audit"]["relevant_document_retrieved"] for row in subset)
        by_dataset[dataset] = {
            "records": len(subset),
            "relevant_document_hits_at_7": hits,
            "relevant_document_misses_at_7": len(subset) - hits,
            "relevant_document_recall_at_7": hits / len(subset),
        }
    total_hits = sum(row["retrieval_audit"]["relevant_document_retrieved"] for row in records)
    cross_dataset_hits = sum(
        hit["dataset"] != row["dataset"] for row in records for hit in row["text_hits"]
    )
    fewer_than_seven = sum(len(row["text_hits"]) != 7 for row in records)
    answer_key_records = sum("answer" in row for row in records)
    audit = {
        "status": "PASS" if not (cross_dataset_hits or fewer_than_seven or answer_key_records) else "FAIL",
        "source_records": len(source_rows),
        "merged_records": len(records),
        "documents": sum(item["documents"] for item in shard_audits),
        "ocr_images": sum(item["ocr"].get("images_ocrd", 0) for item in shard_audits),
        "chunks": len(chunks),
        "top_k": 7,
        "scope": "dataset",
        "embedding_model": shard_audits[0]["embedding_model"],
        "records_with_not_exactly_seven_hits": fewer_than_seven,
        "cross_dataset_hits": cross_dataset_hits,
        "records_retaining_original_answer_key": answer_key_records,
        "answer_used_for_retrieval": False,
        "paper_tab_records": 0,
        "relevant_document_hits_at_7": total_hits,
        "relevant_document_misses_at_7": len(records) - total_hits,
        "relevant_document_recall_at_7": total_hits / len(records),
        "by_dataset": by_dataset,
        "artifacts_sha256": {
            "chunks.jsonl": sha256(chunks_path),
            "chunk_embeddings.npy": sha256(chunk_embeddings_path),
            "query_embeddings.npy": sha256(query_embeddings_path),
            "text_manifest.jsonl": sha256(manifest_path),
        },
    }
    (OUTPUT / "AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
