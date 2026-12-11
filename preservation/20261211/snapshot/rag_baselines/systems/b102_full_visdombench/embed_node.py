#!/usr/bin/env python3
"""Encode eight balanced page shards with one process and eight GPU replicas."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import pathlib

import torch
from PIL import Image

from colqwen_runtime import encode_documents, load_retriever


def encode_shard(rows, asset_root, embedding_root, model, processor, device, max_pages):
    written = skipped = 0
    for row in rows:
        source = asset_root / row["dataset"] / row["document"]
        pages = [source / f"page_{idx:04d}.png" for idx in range(row["pages"])]
        for path in pages:
            if max_pages and written + skipped >= max_pages:
                break
            output = embedding_root / path.relative_to(asset_root).with_suffix(".pt")
            if output.is_file():
                skipped += 1
                continue
            with Image.open(path) as image:
                images = [image.convert("RGB")]
            with torch.cuda.device(device), torch.inference_mode():
                embedding = encode_documents(model, processor, images)[0]
                saved = embedding.to(torch.bfloat16).cpu()
            output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(saved, output)
            written += 1
        if max_pages and written + skipped >= max_pages:
            break
    torch.cuda.synchronize(device)
    return {"device": device, "written": written, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--asset-root", type=pathlib.Path, required=True)
    parser.add_argument("--embedding-root", type=pathlib.Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-model", required=True)
    parser.add_argument("--node-index", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-pages", type=int, default=0)
    args = parser.parse_args()

    if torch.cuda.device_count() < args.workers:
        raise RuntimeError(f"Need {args.workers} GPUs, found {torch.cuda.device_count()}")
    all_rows = [json.loads(line) for line in args.manifest.open()]
    shard_rows = []
    replicas = []
    for local_rank in range(args.workers):
        shard = args.node_index * args.workers + local_rank
        shard_rows.append([row for row in all_rows if row["render_shard"] == shard])
        replicas.append(
            (*load_retriever(args.base_model, args.adapter_model, f"cuda:{local_rank}"), f"cuda:{local_rank}")
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                encode_shard,
                rows,
                args.asset_root,
                args.embedding_root,
                model,
                processor,
                device,
                args.max_pages,
            )
            for rows, (model, processor, device) in zip(shard_rows, replicas)
        ]
        results = [future.result() for future in futures]
    print(json.dumps({"node_index": args.node_index, "results": results}), flush=True)


if __name__ == "__main__":
    main()
