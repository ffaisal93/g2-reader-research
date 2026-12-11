#!/usr/bin/env python3
"""Render and ColQwen-encode one balanced PDF shard on one GPU."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time

import torch
from PIL import Image

from colqwen_runtime import encode_documents, load_retriever


def wait_for_node_initialization() -> None:
    """Prevent inference from overlapping another rank's ROCm model transfer."""
    barrier = os.environ.get("B102_INIT_BARRIER_DIR")
    if not barrier:
        return
    root = pathlib.Path(barrier)
    root.mkdir(parents=True, exist_ok=True)
    rank = os.environ.get("SLURM_PROCID", "0")
    expected = int(os.environ.get("B102_INIT_BARRIER_SIZE", "1"))
    (root / f"ready_{rank}").touch()
    deadline = time.monotonic() + 600
    while len(list(root.glob("ready_*"))) < expected:
        if time.monotonic() > deadline:
            ready = len(list(root.glob("ready_*")))
            raise TimeoutError(f"Only {ready} of {expected} ranks initialized")
        time.sleep(1)


def render(row: dict, asset_root: pathlib.Path) -> list[pathlib.Path]:
    output = asset_root / row["dataset"] / row["document"]
    output.mkdir(parents=True, exist_ok=True)
    expected = [output / f"page_{idx:04d}.png" for idx in range(row["pages"])]
    if all(path.is_file() and path.stat().st_size > 0 for path in expected):
        return expected
    prefix = output / "render"
    subprocess.run(
        ["pdftoppm", "-r", "200", "-png", row["pdf_path"], str(prefix)],
        check=True,
    )
    generated = sorted(output.glob("render-*.png"))
    if len(generated) != row["pages"]:
        raise RuntimeError(f"Rendered {len(generated)}, expected {row['pages']}: {row['pdf_path']}")
    for idx, source in enumerate(generated):
        source.replace(expected[idx])
    return expected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--asset-root", type=pathlib.Path, required=True)
    parser.add_argument("--embedding-root", type=pathlib.Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-model", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-pages", type=int, default=0)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.manifest.open()]
    rows = [row for row in rows if row["render_shard"] == args.shard_index]
    # Forking pdftoppm after ROCm initializes can segfault the parent process.
    # Complete every subprocess-based render before creating a GPU context.
    rendered = [(row, render(row, args.asset_root)) for row in rows]
    model, processor = load_retriever(args.base_model, args.adapter_model, "cuda:0")
    wait_for_node_initialization()
    written = skipped = 0

    for row, pages in rendered:
        if args.max_pages:
            pages = pages[: max(0, args.max_pages - written - skipped)]
        for start in range(0, len(pages), args.batch_size):
            batch_paths = pages[start : start + args.batch_size]
            output_paths = [
                args.embedding_root / path.relative_to(args.asset_root).with_suffix(".pt")
                for path in batch_paths
            ]
            pending = [(path, output) for path, output in zip(batch_paths, output_paths) if not output.is_file()]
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
        if args.max_pages and written + skipped >= args.max_pages:
            break
    print(json.dumps({"shard": args.shard_index, "pdfs": len(rows), "written": written, "skipped": skipped}))


if __name__ == "__main__":
    main()
