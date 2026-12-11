#!/usr/bin/env python3
"""Reload a B81 adapter and produce one held-out grounding response."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from train_grounder import SYSTEM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    row = json.loads(args.record.open().readline())
    processor = AutoProcessor.from_pretrained(args.adapter)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cuda:0"
    )
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    content, images = [], []
    for page in row["candidate_pages"]:
        content.extend([{"type": "text", "text": page["id"] + ":"}, {"type": "image"}])
        with Image.open(page["path"]) as image:
            images.append(image.convert("RGB"))
    content.append({"type": "text", "text": "Question: " + row["question"]})
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": content},
    ]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[rendered], images=[images], return_tensors="pt").to("cuda:0")
    with torch.inference_mode():
        generated = model.generate(**batch, max_new_tokens=256, do_sample=False)
    answer = processor.tokenizer.decode(generated[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    result = {"status": "PASS" if answer else "FAIL", "id": row["id"], "answer": answer}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not answer:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
