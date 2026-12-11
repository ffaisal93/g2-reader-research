#!/usr/bin/env python3
"""Encode question text with the local BGE checkpoint using CLS pooling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, action="append", required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    questions: dict[str, str] = {}
    for source in args.input:
        for line in source.open():
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("id") or row.get("question_id"))
            question = str(row["question"]).strip()
            if qid in questions and questions[qid] != question:
                raise SystemExit(f"conflicting question for {qid}")
            questions[qid] = question

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True, torch_dtype=torch.float16)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    ids = [qid for index, qid in enumerate(questions) if index % args.num_shards == args.shard_index]
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(ids), args.batch_size):
            texts = [questions[qid] for qid in ids[start:start + args.batch_size]]
            tokens = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
            tokens = {key: value.to(device) for key, value in tokens.items()}
            cls = model(**tokens).last_hidden_state[:, 0]
            cls = torch.nn.functional.normalize(cls.float(), p=2, dim=1)
            vectors.append(cls.cpu().numpy())
            print(json.dumps({"encoded": min(start + args.batch_size, len(ids)), "total": len(ids)}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, ids=np.asarray(ids), embeddings=np.concatenate(vectors, axis=0))


if __name__ == "__main__":
    main()
