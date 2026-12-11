#!/usr/bin/env python3
"""Encode rendered pages with ColQwen2-v0.1 on one GPU worker."""

from __future__ import annotations

import argparse
import json
import pathlib

import torch
from PIL import Image

from colqwen_runtime import encode_documents, load_retriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", type=pathlib.Path, required=True)
    parser.add_argument("--embedding-root", type=pathlib.Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-model", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    device = "cuda:0"
    pages = sorted(args.asset_root.glob("*/*/page_*.png"))
    pages = [path for idx, path in enumerate(pages) if idx % args.num_shards == args.shard_index]
    model, processor = load_retriever(args.base_model, args.adapter_model, device)
    written = skipped = 0

    for start in range(0, len(pages), args.batch_size):
        batch_paths = pages[start : start + args.batch_size]
        outputs = [args.embedding_root / path.relative_to(args.asset_root).with_suffix(".pt") for path in batch_paths]
        pending = [(path, output) for path, output in zip(batch_paths, outputs) if not output.is_file()]
        skipped += len(batch_paths) - len(pending)
        if not pending:
            continue
        images = []
        for path, _ in pending:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        with torch.inference_mode():
            embeddings = encode_documents(model, processor, images)
        for embedding, (_, output) in zip(embeddings, pending):
            keep = embedding.norm(dim=-1) > 0
            output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(embedding[keep].to(torch.bfloat16).cpu(), output)
            written += 1
        del embeddings, images
    print(json.dumps({"shard": args.shard_index, "assigned": len(pages), "written": written, "skipped": skipped}))


if __name__ == "__main__":
    main()
