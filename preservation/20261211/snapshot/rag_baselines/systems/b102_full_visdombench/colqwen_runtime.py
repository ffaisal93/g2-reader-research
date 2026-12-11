"""Local, offline loader for the exact ColQwen2-v0.1 retriever."""

from __future__ import annotations

import contextlib
import fcntl
import os
import sys

import torch
from colpali_engine.models import ColQwen2, ColQwen2Processor


@contextlib.contextmanager
def _node_transfer_lock():
    """Serialize ROCm model placement across workers sharing one node."""
    lock_path = os.environ.get("B102_GPU_TRANSFER_LOCK")
    if not lock_path:
        yield
        return
    with open(lock_path, "a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _safe_move(module: torch.nn.Module, device: str) -> torch.nn.Module:
    """Move tensors individually while preserving tied parameter aliases.

    PyTorch 2.11/ROCm on Frontier accepts every ColQwen tensor transfer but
    raises hipErrorInvalidValue in the recursive Module._apply bulk path.
    """
    parameters = {}
    buffers = {}
    with _node_transfer_lock():
        # Force ROCm context creation with a trivial allocation before the
        # first unusual 5-D BF16 convolution tensor is copied.
        warmup = torch.zeros(1, dtype=torch.bfloat16, device=device)
        torch.cuda.synchronize()
        del warmup
        for child_path, child in module.named_modules():
            for name, parameter in list(child._parameters.items()):
                if parameter is None:
                    continue
                key = id(parameter)
                if key not in parameters:
                    try:
                        moved = parameter.detach().to(device)
                    except Exception:
                        print(
                            f"GPU transfer failed: {child_path}.{name} "
                            f"shape={tuple(parameter.shape)} dtype={parameter.dtype}",
                            file=sys.stderr,
                            flush=True,
                        )
                        raise
                    parameters[key] = torch.nn.Parameter(
                        moved, requires_grad=parameter.requires_grad
                    )
                child._parameters[name] = parameters[key]
            for name, buffer in list(child._buffers.items()):
                if buffer is None:
                    continue
                key = id(buffer)
                if key not in buffers:
                    buffers[key] = buffer.detach().to(device)
                child._buffers[name] = buffers[key]
    return module


def load_retriever(base_path: str, adapter_path: str, device: str):
    # Use the exact class invoked by the released VisDoMRAG implementation.
    # Loading through generic Qwen2VL/SentenceTransformers drops ColQwen's
    # custom 128-dimensional projection and its LoRA weights.
    # MIOpen's BF16 Conv3D path fails for Qwen2-VL's 2x14x14 patch kernel on
    # MI250X. PyTorch's native ROCm convolution path supports this shape.
    torch.backends.cudnn.enabled = False
    model = ColQwen2.from_pretrained(
        adapter_path,
        device_map="cpu",
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    )
    model = _safe_move(model.eval(), device)
    processor = ColQwen2Processor.from_pretrained(adapter_path, local_files_only=True)
    return model, processor


def move_batch(batch, device: str):
    moved = {}
    for key, value in batch.items():
        if isinstance(value, list):
            moved[key] = [item.to(device) for item in value]
        else:
            moved[key] = value.to(device)
    return moved


def encode_documents(model, processor, images):
    batch = move_batch(processor.process_images(images), str(model.device))
    embeddings = model(**batch)
    return [embedding[embedding.norm(dim=-1) > 0] for embedding in embeddings]


def encode_queries(model, processor, queries):
    batch = move_batch(processor.process_queries(queries), str(model.device))
    embeddings = model(**batch)
    return [embedding[embedding.norm(dim=-1) > 0] for embedding in embeddings]
