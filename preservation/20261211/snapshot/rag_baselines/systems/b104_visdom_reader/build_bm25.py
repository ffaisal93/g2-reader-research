#!/usr/bin/env python3
"""Reproduce VisDoM's document-wide PDF extraction and BM25 top-5 retrieval."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


DATASETS = {
    "paper_tab": ("paper_tab/paper_tab.csv", "paper_tab/docs"),
    "feta_tab": ("feta_tab/feta_tab.csv", "feta_tab/docs"),
    "scigraphqa": ("scigraphvqa/scigraphqa.csv", "scigraphvqa/docs"),
    "spiqa": ("spiqa/spiqa.csv", "spiqa/docs"),
    "slidevqa": ("slidevqa/slidevqa.csv", "slidevqa/docs"),
}


def extract_pdf(path: Path, cache: Path, tesseract: Path, tessdata: Path) -> tuple[list[str], str]:
    import PyPDF2
    import pytesseract
    from pdf2image import convert_from_path

    key = hashlib.sha256(str(path.resolve()).encode()).hexdigest()
    destination = cache / f"{key}.json"
    if destination.exists():
        value = json.loads(destination.read_text())
        return value["pages"], value["method"]
    with path.open("rb") as stream:
        reader = PyPDF2.PdfReader(stream, strict=False)
        pages = [page.extract_text() or "" for page in reader.pages]
    method = "pypdf2"
    if any(not page.strip() for page in pages):
        pytesseract.pytesseract.tesseract_cmd = str(tesseract)
        os.environ["TESSDATA_PREFIX"] = str(tessdata)
        pages = [
            f"--- Page {index + 1} ---\n{pytesseract.image_to_string(image)}\n"
            for index, image in enumerate(convert_from_path(path))
        ]
        method = "tesseract_document_fallback"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps({"pdf": str(path), "method": method, "pages": pages}, ensure_ascii=False))
    temporary.replace(destination)
    return pages, method


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tesseract", type=Path, required=True)
    parser.add_argument("--tessdata", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    from langchain_text_splitters import RecursiveCharacterTextSplitter

    csv_rel, docs_rel = DATASETS[args.dataset]
    with (args.official / csv_rel).open(newline="", encoding="utf-8") as stream:
        official_rows = list(csv.DictReader(stream))
    unique_docs = set()
    for row in official_rows:
        try:
            unique_docs.update(ast.literal_eval(row.get("documents", "[]")))
        except (ValueError, SyntaxError):
            pass
        doc_path = row.get("doc_path", "").strip()
        if doc_path:
            unique_docs.add(Path(doc_path).name)

    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "extraction"
    cache.mkdir(exist_ok=True)
    docs_root = args.official / docs_rel
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=300)
    methods = Counter()
    missing = []

    def process(doc_id: str):
        candidates = [docs_root / doc_id, docs_root / f"{doc_id}.pdf", docs_root / f"{doc_id.split('_')[0]}.pdf"]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            return doc_id, None, None
        pages, method = extract_pdf(path, cache, args.tesseract, args.tessdata)
        combined = "\n".join(pages)
        values = [
            {"document": doc_id, "rank_in_document": rank, "text": text}
            for rank, text in enumerate(splitter.split_text(combined))
        ]
        return doc_id, method, values

    extracted = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process, doc_id) for doc_id in sorted(unique_docs)]
        for done, future in enumerate(as_completed(futures), 1):
            doc_id, method, values = future.result()
            if values is None:
                missing.append(doc_id)
            else:
                methods[method] += 1
                extracted[doc_id] = values
            if done % 25 == 0 or done == len(unique_docs):
                print(json.dumps({"dataset": args.dataset, "documents_done": done, "documents": len(unique_docs), "chunks": sum(map(len, extracted.values()))}), flush=True)
    chunks = [chunk for doc_id in sorted(extracted) for chunk in extracted[doc_id]]

    tokenized = [chunk["text"].split() for chunk in chunks]
    lengths = np.asarray([len(tokens) for tokens in tokenized], dtype=np.float64)
    average_length = float(lengths.mean())
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    document_frequency = Counter()
    for index, tokens in enumerate(tokenized):
        counts = Counter(tokens)
        for token, frequency in counts.items():
            postings[token].append((index, frequency))
            document_frequency[token] += 1
    number = len(chunks)
    raw_idf = {token: math.log(number - freq + 0.5) - math.log(freq + 0.5) for token, freq in document_frequency.items()}
    average_idf = sum(raw_idf.values()) / len(raw_idf)
    idf = {token: (value if value >= 0 else 0.25 * average_idf) for token, value in raw_idf.items()}

    diagnostic = [json.loads(line) for line in args.diagnostic.open() if line.strip()]
    questions = [row for row in diagnostic if row["dataset"] == args.dataset]
    retrieval = []
    for done, row in enumerate(questions, 1):
        scores = np.zeros(number, dtype=np.float64)
        for token in row["question"].split():
            token_idf = idf.get(token, 0.0)
            for index, frequency in postings.get(token, ()):
                denominator = frequency + 1.5 * (1 - 0.75 + 0.75 * lengths[index] / average_length)
                scores[index] += token_idf * frequency * 2.5 / denominator
        indices = np.argsort(-scores, kind="stable")[:5]
        retrieval.append({
            "id": row["id"], "dataset": args.dataset, "question": row["question"],
            "chunks": [
                {"rank": rank, "score": float(scores[index]), **chunks[int(index)]}
                for rank, index in enumerate(indices, 1)
            ],
        })
        if done % 100 == 0 or done == len(questions):
            print(json.dumps({"dataset": args.dataset, "questions_done": done, "questions": len(questions)}), flush=True)

    with (args.output / "chunks.jsonl").open("w") as stream:
        for chunk in chunks:
            stream.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    with (args.output / "retrieval.jsonl").open("w") as stream:
        for row in retrieval:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "status": "PASS", "dataset": args.dataset, "documents_requested": len(unique_docs),
        "documents_missing": len(missing), "missing": missing, "chunks": len(chunks),
        "questions": len(retrieval), "top_k": 5, "methods": methods,
        "implementation": "VisDoM PyPDF2/Tesseract document fallback + 3000/300 chunks + BM25Okapi defaults",
    }
    (args.output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    if missing or len(retrieval) != len(questions) or any(len(row["chunks"]) != 5 for row in retrieval):
        raise RuntimeError(summary)
    print(json.dumps(summary, indent=2, default=dict))


if __name__ == "__main__":
    main()
