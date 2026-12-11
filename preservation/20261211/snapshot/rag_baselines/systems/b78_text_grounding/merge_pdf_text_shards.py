#!/usr/bin/env python3
"""Merge the three dataset-specific B78 B5 retrieval shards."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
OUTPUT = ROOT / "b78_b5_text_records_v1"
SOURCE = ROOT / "b78_text_grounding_sources_500" / "PDF_QUESTION_VISUAL_EVIDENCE.jsonl"
SHARDS = [OUTPUT / "shards" / name for name in ("qasper", "scigraphqa", "spiqa")]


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
    chunks, chunk_vectors, records_by_id, query_by_id, audits = [], [], {}, {}, []
    for shard in SHARDS:
        audit = json.loads((shard / "AUDIT.json").read_text(encoding="utf-8"))
        if audit["status"] != "PASS":
            raise ValueError(f"failed shard: {shard}: {audit['hard_gate_failures']}")
        audits.append(audit)
        shard_chunks = read_jsonl(shard / "chunks.jsonl")
        shard_chunk_vectors = np.load(shard / "chunk_embeddings.npy")
        if len(shard_chunks) != len(shard_chunk_vectors):
            raise ValueError(f"chunk/vector mismatch: {shard}")
        chunks.extend(shard_chunks)
        chunk_vectors.append(shard_chunk_vectors)
        shard_records = read_jsonl(shard / "text_manifest.jsonl")
        shard_queries = np.load(shard / "query_embeddings.npy")
        if len(shard_records) != len(shard_queries):
            raise ValueError(f"record/query mismatch: {shard}")
        for record, vector in zip(shard_records, shard_queries):
            family_id = record["family_id"]
            if family_id in records_by_id:
                raise ValueError(f"duplicate family ID: {family_id}")
            records_by_id[family_id] = record
            query_by_id[family_id] = vector
    if set(records_by_id) != set(source_order):
        raise ValueError("merged records do not match the 500-record source manifest")
    records = [records_by_id[family_id] for family_id in source_order]
    query_vectors = np.stack([query_by_id[family_id] for family_id in source_order])
    chunk_vectors = np.concatenate(chunk_vectors)
    chunks_path, manifest_path = OUTPUT / "chunks.jsonl", OUTPUT / "text_manifest.jsonl"
    write_jsonl(chunks_path, chunks)
    write_jsonl(manifest_path, records)
    np.save(OUTPUT / "chunk_embeddings.npy", chunk_vectors)
    np.save(OUTPUT / "query_embeddings.npy", query_vectors)

    extraction = OUTPUT / "extraction"
    extraction.mkdir(exist_ok=True)
    for shard in SHARDS:
        for source in (shard / "extraction").glob("*.json"):
            destination = extraction / source.name
            if destination.exists():
                if destination.read_bytes() != source.read_bytes():
                    raise ValueError(f"extraction cache collision: {source.name}")
            else:
                os.link(source, destination)
    fewer = sum(len(row["text_hits"]) != 7 for row in records)
    cross = sum(hit["dataset"] != row["dataset"] for row in records for hit in row["text_hits"])
    missing_questions = sum(not row.get("question") for row in records)
    by_dataset = {}
    for dataset in sorted({row["dataset"] for row in records}):
        subset = [row for row in records if row["dataset"] == dataset]
        hits = sum(row["retrieval_audit"]["source_document_retrieved"] for row in subset)
        by_dataset[dataset] = {
            "records": len(subset), "source_document_hits_at_7": hits,
            "source_document_misses_at_7": len(subset) - hits,
            "source_document_recall_at_7": hits / len(subset),
        }
    failures = []
    if fewer: failures.append("records without exactly seven chunks")
    if cross: failures.append("cross-dataset retrieval hits")
    if missing_questions: failures.append("missing questions")
    audit = {
        "status": "PASS" if not failures else "FAIL",
        "hard_gate_failures": failures,
        "records": len(records), "documents": sum(a["documents"] for a in audits),
        "chunks": len(chunks), "top_k": 7, "scope": "dataset",
        "records_without_exactly_seven_hits": fewer,
        "cross_dataset_hits": cross, "missing_questions": missing_questions,
        "answer_used_for_retrieval": False, "by_dataset": by_dataset,
        "extraction": dict(sum((Counter(a["extraction"]) for a in audits), Counter())),
        "artifacts_sha256": {
            "chunks.jsonl": sha256(chunks_path),
            "text_manifest.jsonl": sha256(manifest_path),
            "chunk_embeddings.npy": sha256(OUTPUT / "chunk_embeddings.npy"),
            "query_embeddings.npy": sha256(OUTPUT / "query_embeddings.npy"),
        },
    }
    (OUTPUT / "AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
