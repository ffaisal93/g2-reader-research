#!/usr/bin/env python3
"""Merge disjoint embedding shards."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--input", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()
ids, vectors = [], []
for path in sorted(args.input.glob("part_*.npz")):
    value = np.load(path)
    ids.extend(value["ids"].tolist())
    vectors.append(value["embeddings"])
if len(ids) != len(set(ids)):
    raise SystemExit("duplicate embedding ids")
np.savez_compressed(args.output, ids=np.asarray(ids), embeddings=np.concatenate(vectors, axis=0))
print(f"merged {len(ids)} embeddings into {args.output}")
