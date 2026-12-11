#!/usr/bin/env python3
import argparse
import torch
from PIL import Image
from colqwen_runtime import encode_documents, encode_queries, load_retriever

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--image", required=True)
a = p.parse_args()
model, processor = load_retriever("", a.model, "cuda:0")
with Image.open(a.image) as source:
    documents = encode_documents(model, processor, [source.convert("RGB")])
queries = encode_queries(model, processor, ["What information is shown?"])
scores = processor.score_multi_vector(queries, documents, device="cuda:0")
keep = documents[0].norm(dim=-1) > 0
saved = documents[0][keep].to(torch.bfloat16).cpu()
torch.save(saved, "/tmp/b102_debug_embedding.pt")
print("EXACT_PASS", tuple(documents[0].shape), tuple(queries[0].shape), scores.tolist(), flush=True)
