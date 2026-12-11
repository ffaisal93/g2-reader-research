#!/usr/bin/env python3
"""Build B5-style text retrieval records for the paired B75 SFT families.

The B75 bundle contains five materialized images per question rather than the
original PDFs used by B5.  This utility therefore uses the available B5 OCR
fallback (Tesseract) on each unique source image, groups the relevant images
belonging to one SFT family as a document, applies the released 3000/300
recursive character splitter, embeds chunks with BGE, and materializes top-k
text hits for every question.

Reference answers are copied only as audit metadata.  They are never used for
OCR, chunking, embedding, candidate selection, or ranking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"
OWNER_RE = re.compile(r"^(?P<owner>.+)_(?P<page>\d+)\.[^.]+$")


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def remap_path(path: str, old_prefix: str | None, new_prefix: str | None) -> Path:
    if old_prefix and new_prefix and path.startswith(old_prefix):
        return Path(new_prefix + path[len(old_prefix) :])
    return Path(path)


def build_image_owner(rows: list[dict], old_prefix: str | None, new_prefix: str | None) -> dict[Path, str]:
    """Map every ground-truth relevant asset to its owning family.

    Distractor assets are relevant assets owned by another selected family.
    Resolving ownership from relevant positions prevents filename parsing from
    silently changing family identifiers containing punctuation.
    """
    owners: dict[Path, str] = {}
    for row in rows:
        for position in row["relevant_positions"]:
            path = remap_path(row["image_paths"][position], old_prefix, new_prefix).resolve()
            previous = owners.setdefault(path, row["family_id"])
            if previous != row["family_id"]:
                raise ValueError(f"asset has two owners: {path}: {previous}, {row['family_id']}")
    return owners


def ordered_document_images(image_owner: dict[Path, str]) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    for path, owner in image_owner.items():
        grouped[owner].append(path)

    def page_number(path: Path) -> tuple[int, str]:
        match = OWNER_RE.match(path.name)
        return (int(match.group("page")) if match else 0, path.name)

    return {owner: sorted(paths, key=page_number) for owner, paths in grouped.items()}


def configure_tesseract(
    root: Path | None,
    command: Path | None,
    tessdata: Path | None,
) -> None:
    import pytesseract

    if root:
        library_path = root / "usr/lib/x86_64-linux-gnu"
        previous = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = str(library_path) + (f":{previous}" if previous else "")
        command = command or root / "usr/bin/tesseract"
        tessdata = tessdata or root / "usr/share/tesseract-ocr/5/tessdata"
    if command:
        pytesseract.pytesseract.tesseract_cmd = str(command)
    if tessdata:
        os.environ["TESSDATA_PREFIX"] = str(tessdata)


def ocr_documents(
    documents: dict[str, list[Path]],
    cache: Path,
    tesseract_root: Path | None,
    tesseract_command: Path | None,
    tessdata: Path | None,
    workers: int,
) -> tuple[dict[str, list[str]], Counter]:
    from PIL import Image
    import pytesseract

    configure_tesseract(tesseract_root, tesseract_command, tessdata)
    cache.mkdir(parents=True, exist_ok=True)
    def process(item: tuple[str, list[Path]]) -> tuple[str, list[str], Counter]:
        document, paths = item
        local_counts: Counter = Counter()
        key = hashlib.sha256(document.encode()).hexdigest()
        destination = cache / f"{key}.json"
        if destination.exists():
            cached = json.loads(destination.read_text())
            if cached.get("document") == document and cached.get("image_paths") == [str(path) for path in paths]:
                local_counts["cached_documents"] += 1
                return document, cached["pages"], local_counts
        pages = []
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
            with Image.open(path) as image:
                text = pytesseract.image_to_string(image.convert("RGB")).strip()
            pages.append(text)
            local_counts["images_ocrd"] += 1
            if not text:
                local_counts["blank_ocr_pages"] += 1
        record = {
            "document": document,
            "image_paths": [str(path) for path in paths],
            "pages": pages,
            "text_method": "tesseract_image_fallback",
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        local_counts["built_documents"] += 1
        return document, pages, local_counts

    result: dict[str, list[str]] = {}
    counts: Counter = Counter()
    items = sorted(documents.items())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process, item) for item in items]
        for completed, future in enumerate(as_completed(futures), start=1):
            document, pages, local_counts = future.result()
            result[document] = pages
            counts.update(local_counts)
            if completed % 25 == 0 or completed == len(documents):
                print(json.dumps({"ocr_documents": completed, "total": len(documents)}), flush=True)
    return result, counts


def make_chunks(
    documents: dict[str, list[str]],
    document_datasets: dict[str, str],
    size: int,
    overlap: int,
) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks = []
    for document, pages in sorted(documents.items()):
        combined = "\n".join(f"--- Page {index + 1} ---\n{text}\n" for index, text in enumerate(pages))
        for index, text in enumerate(splitter.split_text(combined)):
            chunks.append({
                "chunk_id": f"{document}::chunk-{index}",
                "document": document,
                "dataset": document_datasets[document],
                "text": text,
                "rank_in_document": index,
                "text_method": "tesseract_image_fallback",
            })
    return chunks


def candidate_documents(row: dict, scope: str) -> set[str] | None:
    if scope == "full":
        return None
    if scope == "dataset":
        return None
    return {row["family_id"], *row.get("distractor_ids", [])}


def retrieve(
    rows: list[dict],
    chunks: list[dict],
    model_name_or_path: str,
    device: str,
    batch_size: int,
    top_k: int,
    scope: str,
    output: Path,
    gpu_count: int,
) -> tuple[list[dict], dict]:
    import numpy as np
    from sentence_transformers import SentenceTransformer

    encode_device: str | list[str] = device
    model_device = device
    if device == "cuda" and gpu_count > 1:
        encode_device = [f"cuda:{index}" for index in range(gpu_count)]
        model_device = "cpu"
    model = SentenceTransformer(model_name_or_path, device=model_device)
    chunk_embeddings = model.encode(
        [chunk["text"] for chunk in chunks],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        device=encode_device,
    ).astype("float32")
    query_embeddings = model.encode(
        [row["question"] for row in rows],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        device=encode_device,
    ).astype("float32")
    np.save(output / "chunk_embeddings.npy", chunk_embeddings)
    np.save(output / "query_embeddings.npy", query_embeddings)

    by_document: dict[str, list[int]] = defaultdict(list)
    for index, chunk in enumerate(chunks):
        by_document[chunk["document"]].append(index)

    records = []
    fewer_than_k = 0
    cross_dataset_hits = 0
    relevant_document_hits = 0
    relevant_chunk_counts = []
    for row, query in zip(rows, query_embeddings):
        allowed = candidate_documents(row, scope)
        if scope == "dataset":
            indices = [index for index, chunk in enumerate(chunks) if chunk["dataset"] == row["dataset"]]
        elif allowed is None:
            indices = list(range(len(chunks)))
        else:
            indices = [index for document in sorted(allowed) for index in by_document.get(document, [])]
        if not indices:
            hits = []
        else:
            scores = chunk_embeddings[indices] @ query
            order = np.argsort(-scores)[:top_k]
            hits = [{**chunks[indices[position]], "score": float(scores[position])} for position in order]
        if len(hits) < top_k:
            fewer_than_k += 1
        relevant_ranks = [
            rank for rank, hit in enumerate(hits, start=1)
            if hit["document"] == row["family_id"]
        ]
        relevant_chunk_counts.append(len(relevant_ranks))
        relevant_document_hits += bool(relevant_ranks)
        cross_dataset_hits += sum(hit["dataset"] != row["dataset"] for hit in hits)
        source_metadata = {key: value for key, value in row.items() if key != "answer"}
        records.append({
            **source_metadata,
            "question_id": row["family_id"],
            "reference_answer": row["answer"],
            "text_hits": hits,
            "retrieval_audit": {
                "relevant_document_retrieved": bool(relevant_ranks),
                "relevant_chunk_count": len(relevant_ranks),
                "relevant_chunk_ranks": relevant_ranks,
            },
            "text_retrieval": {
                "model": model_name_or_path,
                "top_k": top_k,
                "scope": scope,
                "chunk_size": 3000,
                "chunk_overlap": 300,
                "answer_used_for_retrieval": False,
            },
        })
    return records, {
        "records_with_fewer_than_top_k": fewer_than_k,
        "cross_dataset_hits": cross_dataset_hits,
        "relevant_document_hits_at_7": relevant_document_hits,
        "relevant_document_misses_at_7": len(rows) - relevant_document_hits,
        "relevant_document_recall_at_7": relevant_document_hits / len(rows),
        "records_by_relevant_chunk_count": dict(sorted(Counter(relevant_chunk_counts).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=7)
    parser.add_argument("--scope", choices=("candidate", "dataset", "full"), default="dataset")
    parser.add_argument("--chunk-size", type=int, default=3000)
    parser.add_argument("--chunk-overlap", type=int, default=300)
    parser.add_argument("--old-prefix")
    parser.add_argument("--new-prefix")
    parser.add_argument("--tesseract-root", type=Path)
    parser.add_argument("--tesseract-command", type=Path)
    parser.add_argument("--tessdata", type=Path)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--ocr-workers", type=int, default=16)
    args = parser.parse_args()
    if args.chunk_size != 3000 or args.chunk_overlap != 300:
        parser.error("B5 compatibility requires --chunk-size 3000 --chunk-overlap 300")
    if args.top_k != 7:
        parser.error("the B5 paper-depth path requires --top-k 7")

    all_rows = read_jsonl(args.manifest)
    rows = all_rows
    if args.datasets:
        requested = set(args.datasets)
        available = {row["dataset"] for row in all_rows}
        unknown = requested - available
        if unknown:
            parser.error(f"unknown datasets: {sorted(unknown)}")
        rows = [row for row in all_rows if row["dataset"] in requested]
    if len({row["family_id"] for row in all_rows}) != len(all_rows):
        raise ValueError("duplicate family_id in manifest")
    if any(re.sub(r"[^a-z0-9]", "", row["dataset"].lower()) == "papertab" for row in all_rows):
        raise ValueError("PaperTab is evaluation-only")
    args.output.mkdir(parents=True, exist_ok=True)
    all_owners = build_image_owner(all_rows, args.old_prefix, args.new_prefix)
    all_documents = ordered_document_images(all_owners)
    all_document_datasets = {row["family_id"]: row["dataset"] for row in all_rows}
    selected_datasets = {row["dataset"] for row in rows}
    documents = {
        document: paths for document, paths in all_documents.items()
        if all_document_datasets[document] in selected_datasets
    }
    document_datasets = {
        document: all_document_datasets[document] for document in documents
    }
    unresolved = []
    unowned_visual_distractor_occurrences = 0
    for row in rows:
        relevant_positions = set(row["relevant_positions"])
        for position, path_string in enumerate(row["image_paths"]):
            path = remap_path(path_string, args.old_prefix, args.new_prefix).resolve()
            if position in relevant_positions and path not in all_owners:
                unresolved.append(str(path))
            elif position not in relevant_positions and path not in all_owners:
                unowned_visual_distractor_occurrences += 1
    if unresolved:
        raise ValueError(f"{len(unresolved)} image occurrences have no source-family owner; first: {unresolved[0]}")

    ocr, ocr_counts = ocr_documents(
        documents,
        args.output / "ocr",
        args.tesseract_root,
        args.tesseract_command,
        args.tessdata,
        args.ocr_workers,
    )
    chunks = make_chunks(ocr, document_datasets, args.chunk_size, args.chunk_overlap)
    if not chunks:
        raise ValueError("OCR produced no chunks")
    chunks_path = args.output / "chunks.jsonl"
    write_jsonl(chunks_path, chunks)
    records, retrieval_counts = retrieve(
        rows,
        chunks,
        args.model,
        args.device,
        args.batch_size,
        args.top_k,
        args.scope,
        args.output,
        args.gpu_count,
    )
    manifest_path = args.output / "text_manifest.jsonl"
    write_jsonl(manifest_path, records)
    expected_records = 220 * len({row["dataset"] for row in rows})
    hard_gate_failures = []
    if len(records) != expected_records:
        hard_gate_failures.append(f"expected {expected_records} records, found {len(records)}")
    if retrieval_counts["records_with_fewer_than_top_k"]:
        hard_gate_failures.append("one or more records have fewer than seven hits")
    if retrieval_counts["cross_dataset_hits"]:
        hard_gate_failures.append("cross-dataset retrieval hits detected")
    if ocr_counts.get("blank_ocr_pages", 0):
        hard_gate_failures.append("one or more OCR pages are blank")
    audit = {
        "status": "PASS" if not hard_gate_failures else "FAIL",
        "hard_gate_failures": hard_gate_failures,
        "source_manifest": str(args.manifest),
        "source_manifest_sha256": sha256(args.manifest),
        "records": len(records),
        "datasets": dict(sorted(Counter(row["dataset"] for row in rows).items())),
        "documents": len(documents),
        "chunks": len(chunks),
        "top_k": args.top_k,
        "scope": args.scope,
        "embedding_model": args.model,
        "embedding_gpu_count": args.gpu_count,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "text_extraction": "tesseract_image_fallback",
        "deviation_from_b5": (
            "The B75 bundle provides materialized images, not original PDFs; native PyPDF2 "
            "extraction is unavailable, so every page uses the B5 Tesseract fallback."
        ),
        "answer_used_for_retrieval": False,
        "paper_tab_records": 0,
        "unowned_visual_distractor_occurrences_ignored": unowned_visual_distractor_occurrences,
        "distractor_policy": (
            "Visual-only distractor pages whose families are outside the selected question "
            "corpus are not OCRed or indexed; dataset-scope text retrieval uses documents "
            "owned by selected ground-truth relevant families."
        ),
        "ocr": dict(ocr_counts),
        **retrieval_counts,
        "artifacts_sha256": {
            "chunks.jsonl": sha256(chunks_path),
            "text_manifest.jsonl": sha256(manifest_path),
        },
    }
    (args.output / "AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
