#!/usr/bin/env python3
import argparse
import torch
from colpali_engine.models import ColQwen2

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
a = p.parse_args()
m = ColQwen2.from_pretrained(a.model, device_map="cpu", local_files_only=True, torch_dtype=torch.bfloat16)
print("loaded", sum(x.numel() for x in m.parameters()), flush=True)
for kind, iterator in (("parameter", m.named_parameters()), ("buffer", m.named_buffers())):
    for index, (name, tensor) in enumerate(iterator):
        try:
            moved = tensor.detach().to("cuda:0")
            del moved
        except Exception as exc:
            print("FAIL", kind, index, name, tuple(tensor.shape), tensor.dtype, tensor.device, repr(exc), flush=True)
            raise
print("ALL_TRANSFERABLE", flush=True)
