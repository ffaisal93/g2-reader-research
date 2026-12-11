#!/usr/bin/env python3
"""Rerun the frozen VisDoM BM25 index using B82 SEARCH outputs as queries."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--chunks-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.open() if line.strip()]
    output_rows = []
    changed = 0
    for dataset in sorted({row["dataset"] for row in rows}):
        chunk_file = args.chunks_root / dataset / "chunks.jsonl"
        chunks = [json.loads(line) for line in chunk_file.open() if line.strip()]
        tokens = [chunk["text"].split() for chunk in chunks]
        lengths = np.asarray([len(value) for value in tokens], dtype=np.float64)
        average_length = float(lengths.mean())
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        document_frequency = Counter()
        for index, value in enumerate(tokens):
            counts = Counter(value)
            for token, frequency in counts.items():
                postings[token].append((index, frequency))
                document_frequency[token] += 1
        number = len(chunks)
        raw_idf = {token: math.log(number - frequency + 0.5) - math.log(frequency + 0.5)
                   for token, frequency in document_frequency.items()}
        average_idf = sum(raw_idf.values()) / len(raw_idf)
        idf = {token: value if value >= 0 else 0.25 * average_idf for token, value in raw_idf.items()}
        original = {
            row["id"]: row["chunks"]
            for line in (args.chunks_root / dataset / "retrieval.jsonl").open()
            for row in [json.loads(line)]
        }
        for row in (item for item in rows if item["dataset"] == dataset):
            scores = np.zeros(number, dtype=np.float64)
            for token in row["search"].split():
                token_idf = idf.get(token, 0.0)
                for index, frequency in postings.get(token, ()):
                    denominator = frequency + 1.5 * (1 - 0.75 + 0.75 * lengths[index] / average_length)
                    scores[index] += token_idf * frequency * 2.5 / denominator
            indices = np.argsort(-scores, kind="stable")[:5]
            selected = [
                {"rank": rank, "score": float(scores[index]), **chunks[int(index)]}
                for rank, index in enumerate(indices, 1)
            ]
            old_keys = [(x.get("document"), x.get("rank_in_document")) for x in original[row["id"]]]
            new_keys = [(x.get("document"), x.get("rank_in_document")) for x in selected]
            changed += old_keys != new_keys
            output_rows.append({
                "id": row["id"], "dataset": dataset, "question": row["question"],
                "search_query": row["search"], "chunks": selected,
            })
    if len(output_rows) != 2271 or any(len(row["chunks"]) != 5 for row in output_rows):
        raise RuntimeError(len(output_rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for row in output_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"status": "PASS", "records": len(output_rows), "top5_changed_vs_raw_question": changed}
    (args.output.parent / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
