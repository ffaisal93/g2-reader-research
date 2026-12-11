#!/usr/bin/env python3
"""Retrieve official top-five visual pages for one query shard."""

from __future__ import annotations

import argparse
import json
import pathlib

import torch

from colqwen_runtime import encode_queries, load_retriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=pathlib.Path, required=True)
    parser.add_argument("--asset-root", type=pathlib.Path, required=True)
    parser.add_argument("--embedding-root", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-model", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()

    device = "cuda:0"
    records = [json.loads(line) for line in args.questions.open()]
    records = [row for idx, row in enumerate(records) if idx % args.num_shards == args.shard_index]
    output_dir = args.output / "records"
    output_dir.mkdir(parents=True, exist_ok=True)
    model, processor = load_retriever(args.base_model, args.adapter_model, device)
    completed = skipped = 0

    for record in records:
        output_path = output_dir / f"{record['question_id']}.json"
        if output_path.is_file():
            skipped += 1
            continue
        candidates = []
        for document in record["candidate_documents"]:
            candidates.extend(sorted((args.embedding_root / record["dataset"] / document).glob("page_*.pt")))
        if not candidates:
            raise RuntimeError(f"No candidate embeddings for {record['question_id']}")
        passages = [torch.load(path, map_location="cpu", weights_only=True) for path in candidates]
        with torch.inference_mode():
            query = encode_queries(model, processor, [record["question"]])
            scores = processor.score_multi_vector(query, passages, device=device)[0].to(torch.float32).cpu()
        top = torch.argsort(scores, descending=True)[:5].tolist()
        retrieved = []
        image_paths = []
        for rank, idx in enumerate(top, start=1):
            embedding_path = candidates[idx]
            image_path = args.asset_root / embedding_path.relative_to(args.embedding_root).with_suffix(".png")
            image_paths.append(str(image_path.resolve()))
            retrieved.append(
                {
                    "rank": rank,
                    "document": embedding_path.parent.name,
                    "page": int(embedding_path.stem.split("_")[-1]),
                    "score": float(scores[idx]),
                    "image_path": str(image_path.resolve()),
                }
            )
        result = dict(record)
        result["image_paths"] = image_paths
        result["retrieval"] = retrieved
        result["retriever"] = "vidore/colqwen2-v0.1"
        result["top_k"] = 5
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        completed += 1
        del passages, query, scores
    print(json.dumps({"shard": args.shard_index, "assigned": len(records), "completed": completed, "skipped": skipped}))


if __name__ == "__main__":
    main()
