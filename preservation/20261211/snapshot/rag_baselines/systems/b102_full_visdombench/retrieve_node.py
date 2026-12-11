#!/usr/bin/env python3
"""Retrieve 64 query shards using one process and eight GPU replicas per node."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import pathlib

import torch

from colqwen_runtime import encode_queries, load_retriever


def retrieve_shard(records, args, model, processor, device, shard):
    output_dir = args.output / "records"
    output_dir.mkdir(parents=True, exist_ok=True)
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
        with torch.cuda.device(device), torch.inference_mode():
            query = encode_queries(model, processor, [record["question"]])
            scores = processor.score_multi_vector(query, passages, device=device)[0].float().cpu()
        top = torch.argsort(scores, descending=True)[:5].tolist()
        retrieved = []
        image_paths = []
        for rank, idx in enumerate(top, start=1):
            embedding_path = candidates[idx]
            image_path = args.asset_root / embedding_path.relative_to(args.embedding_root).with_suffix(".png")
            image_paths.append(str(image_path.resolve()))
            retrieved.append({
                "rank": rank,
                "document": embedding_path.parent.name,
                "page": int(embedding_path.stem.split("_")[-1]),
                "score": float(scores[idx]),
                "image_path": str(image_path.resolve()),
            })
        result = dict(record)
        result.update({
            "image_paths": image_paths,
            "retrieval": retrieved,
            "retriever": "vidore/colqwen2-v0.1",
            "top_k": 5,
        })
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        completed += 1
    torch.cuda.synchronize(device)
    return {"shard": shard, "assigned": len(records), "completed": completed, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=pathlib.Path, required=True)
    parser.add_argument("--asset-root", type=pathlib.Path, required=True)
    parser.add_argument("--embedding-root", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-model", required=True)
    parser.add_argument("--node-index", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--num-shards", type=int, default=64)
    args = parser.parse_args()

    all_records = [json.loads(line) for line in args.questions.open()]
    replicas = []
    shards = []
    for local_rank in range(args.workers):
        shard = args.node_index * args.workers + local_rank
        shards.append((shard, [row for idx, row in enumerate(all_records) if idx % args.num_shards == shard]))
        replicas.append(
            (*load_retriever(args.base_model, args.adapter_model, f"cuda:{local_rank}"), f"cuda:{local_rank}")
        )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(retrieve_shard, records, args, model, processor, device, shard)
            for (shard, records), (model, processor, device) in zip(shards, replicas)
        ]
        results = [future.result() for future in futures]
    print(json.dumps({"node_index": args.node_index, "results": results}), flush=True)


if __name__ == "__main__":
    main()
