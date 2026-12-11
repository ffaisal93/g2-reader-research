#!/usr/bin/env python3
"""Build VisDoM/B5-style text chunks and top-7 retrieval from real PDFs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_one(row: dict, cache: Path, tesseract: Path, dpi: int) -> tuple[dict, Counter]:
    from PyPDF2 import PdfReader

    pdf = Path(row["pdf_path"])
    if not pdf.is_file():
        raise FileNotFoundError(pdf)
    destination = cache / f'{row["pdf_sha256"]}.json'
    if destination.exists():
        cached = json.loads(destination.read_text(encoding="utf-8"))
        if cached.get("pdf_sha256") == row["pdf_sha256"] and cached.get("pages"):
            return cached, Counter(cached_documents=1)

    reader = PdfReader(str(pdf))
    native_pages = [(page.extract_text() or "").strip() for page in reader.pages]
    counts = Counter(pdf_pages=len(native_pages))
    if native_pages and all(native_pages):
        pages = native_pages
        method = "pypdf2_embedded_text"
        counts["pypdf2_documents"] += 1
    else:
        # Released VisDoM behavior is document-wide fallback: one blank page
        # causes all pages in that PDF to be rendered and OCRed.
        pages = []
        method = "tesseract_document_fallback"
        counts["tesseract_documents"] += 1
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            prefix = Path(tmp) / "page"
            subprocess.run(
                ["pdftoppm", "-r", str(dpi), "-jpeg", str(pdf), str(prefix)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            images = sorted(Path(tmp).glob("page-*.jpg"))
            if len(images) != len(native_pages):
                raise RuntimeError(f"rendered {len(images)} of {len(native_pages)} pages for {pdf}")
            for image in images:
                completed = subprocess.run(
                    [str(tesseract), str(image), "stdout", "-l", "eng"],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                pages.append(completed.stdout.strip())
                counts["ocr_pages"] += 1
    counts["blank_extracted_pages"] += sum(not page for page in pages)
    record = {
        "dataset": row["dataset"],
        "document_id": row["document_id"],
        "family_id": row["family_id"],
        "pdf_path": str(pdf),
        "pdf_sha256": row["pdf_sha256"],
        "text_method": method,
        "pages": pages,
    }
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    counts["built_documents"] += 1
    return record, counts


def extract_all(rows: list[dict], cache: Path, tesseract: Path, dpi: int, workers: int):
    cache.mkdir(parents=True, exist_ok=True)
    records, counts = {}, Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(extract_one, row, cache, tesseract, dpi) for row in rows]
        for completed, future in enumerate(as_completed(futures), 1):
            record, local = future.result()
            records[record["family_id"]] = record
            counts.update(local)
            if completed % 20 == 0 or completed == len(rows):
                print(json.dumps({"extracted": completed, "total": len(rows)}), flush=True)
    return records, counts


def make_chunks(rows: list[dict], extracted: dict[str, dict], size: int, overlap: int) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks = []
    for row in rows:
        source = extracted[row["family_id"]]
        combined = "\n".join(
            f'--- Page {number} ---\n{text}\n' for number, text in enumerate(source["pages"], 1)
        )
        document = f'{row["dataset"]}::{row["document_id"]}'
        for index, text in enumerate(splitter.split_text(combined)):
            chunks.append({
                "chunk_id": f"{document}::chunk-{index}",
                "document": document,
                "document_id": row["document_id"],
                "family_id": row["family_id"],
                "dataset": row["dataset"],
                "text": text,
                "rank_in_document": index,
                "text_method": source["text_method"],
            })
    return chunks


def retrieve(rows: list[dict], chunks: list[dict], model_path: str, device: str,
             gpu_count: int, batch_size: int, top_k: int, output: Path):
    import numpy as np
    from sentence_transformers import SentenceTransformer

    encode_device: str | list[str] = device
    model_device = device
    if device == "cuda" and gpu_count > 1:
        encode_device = [f"cuda:{index}" for index in range(gpu_count)]
        model_device = "cpu"
    model = SentenceTransformer(model_path, device=model_device)
    chunk_embeddings = model.encode(
        [chunk["text"] for chunk in chunks], batch_size=batch_size,
        normalize_embeddings=True, show_progress_bar=True, device=encode_device,
    ).astype("float32")
    query_embeddings = model.encode(
        [row["question"] for row in rows], batch_size=batch_size,
        normalize_embeddings=True, show_progress_bar=True, device=encode_device,
    ).astype("float32")
    np.save(output / "chunk_embeddings.npy", chunk_embeddings)
    np.save(output / "query_embeddings.npy", query_embeddings)

    records, relevant_hits, fewer = [], 0, 0
    for row, query in zip(rows, query_embeddings):
        scores = chunk_embeddings @ query
        order = np.argsort(-scores)[:top_k]
        hits = [{**chunks[index], "score": float(scores[index])} for index in order]
        ranks = [rank for rank, hit in enumerate(hits, 1) if hit["family_id"] == row["family_id"]]
        relevant_hits += bool(ranks)
        fewer += len(hits) < top_k
        records.append({
            "dataset": row["dataset"],
            "document_id": row["document_id"],
            "family_id": row["family_id"],
            "pdf_path": row["pdf_path"],
            "question": row["question"],
            "reference_answer": row.get("reference_answer"),
            "visual_evidence_answer": row.get("visual_evidence_answer"),
            "visual_label_status": row.get("visual_label_status"),
            "final_split": row.get("final_split"),
            "text_hits": hits,
            "retrieval_audit": {
                "source_document_retrieved": bool(ranks),
                "source_chunk_ranks": ranks,
            },
            "text_retrieval": {
                "model": model_path, "top_k": top_k, "scope": "dataset",
                "chunk_size": 3000, "chunk_overlap": 300,
                "answer_used_for_retrieval": False,
            },
        })
    return records, {
        "records_with_fewer_than_top_k": fewer,
        "source_document_hits_at_7": relevant_hits,
        "source_document_misses_at_7": len(rows) - relevant_hits,
        "source_document_recall_at_7": relevant_hits / len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-count", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=7)
    parser.add_argument("--chunk-size", type=int, default=3000)
    parser.add_argument("--chunk-overlap", type=int, default=300)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--tesseract", type=Path, required=True)
    parser.add_argument("--ocr-dpi", type=int, default=200)
    args = parser.parse_args()
    if (args.chunk_size, args.chunk_overlap, args.top_k) != (3000, 300, 7):
        parser.error("B5 compatibility requires chunk-size=3000, overlap=300, top-k=7")
    rows = [row for row in read_jsonl(args.manifest) if row["dataset"] == args.dataset]
    if not rows:
        parser.error(f"no records for dataset {args.dataset}")
    if len({row["family_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate family IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    extracted, extraction_counts = extract_all(
        rows, args.output / "extraction", args.tesseract, args.ocr_dpi, args.workers,
    )
    chunks = make_chunks(rows, extracted, args.chunk_size, args.chunk_overlap)
    if not chunks:
        raise ValueError("no chunks produced")
    chunks_path = args.output / "chunks.jsonl"
    write_jsonl(chunks_path, chunks)
    records, retrieval_counts = retrieve(
        rows, chunks, args.model, args.device, args.gpu_count,
        args.batch_size, args.top_k, args.output,
    )
    manifest_path = args.output / "text_manifest.jsonl"
    write_jsonl(manifest_path, records)
    failures = []
    warnings = []
    if extraction_counts["blank_extracted_pages"]:
        warnings.append("blank source pages remain after document-wide OCR; inspect rendered pages")
    if retrieval_counts["records_with_fewer_than_top_k"]:
        failures.append("records with fewer than seven hits")
    audit = {
        "status": "PASS" if not failures else "FAIL",
        "hard_gate_failures": failures,
        "warnings": warnings,
        "source_manifest": str(args.manifest),
        "source_manifest_sha256": file_sha256(args.manifest),
        "dataset": args.dataset,
        "records": len(records),
        "documents": len(extracted),
        "chunks": len(chunks),
        "top_k": 7,
        "scope": "dataset",
        "chunk_size": 3000,
        "chunk_overlap": 300,
        "embedding_model": args.model,
        "embedding_gpu_count": args.gpu_count,
        "answer_used_for_retrieval": False,
        "text_extraction_policy": "PyPDF2 for all pages; whole-document Tesseract fallback if any page is blank",
        "extraction": dict(extraction_counts),
        **retrieval_counts,
        "artifacts_sha256": {
            "chunks.jsonl": file_sha256(chunks_path),
            "text_manifest.jsonl": file_sha256(manifest_path),
        },
    }
    (args.output / "AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
