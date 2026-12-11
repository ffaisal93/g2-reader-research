#!/usr/bin/env python3
"""Train a fused keep/edit solver; equal-weight decision and revision losses."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

import torch
from accelerate import Accelerator
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForMultimodalLM, AutoProcessor, get_cosine_schedule_with_warmup


class Rows(Dataset):
    def __init__(self, path: Path):
        self.rows = [json.loads(line) for line in path.open() if line.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class Collator:
    def __init__(self, processor, cutoff: int, visual: bool = False, max_pixels: int = 250880):
        self.processor, self.cutoff = processor, cutoff
        self.visual, self.max_pixels = visual, max_pixels

    def image(self, path: str) -> Image.Image:
        image = Image.open(path).convert("RGB")
        pixels = image.width * image.height
        if pixels > self.max_pixels:
            scale = math.sqrt(self.max_pixels / pixels)
            image = image.resize((max(1, round(image.width * scale)),
                                  max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
        return image

    def __call__(self, batch):
        if len(batch) != 1:
            raise ValueError("micro batch must be one")
        messages = batch[0]["messages"]
        images = []
        if self.visual:
            content = []
            for page in batch[0]["pages"]:
                content.extend([{"type": "text", "text": page["id"] + ":"}, {"type": "image"}])
                images.append(self.image(page["path"]))
            content.append({"type": "text", "text": messages[1]["content"]})
            messages = [
                {"role": "system", "content": [{"type": "text", "text": messages[0]["content"]}]},
                {"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": messages[2]["content"]}]},
            ]
        full_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        prompt_text = self.processor.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        vision = {"images": images} if images else {}
        full = self.processor(text=[full_text], padding=True, truncation=not self.visual,
                              max_length=self.cutoff if not self.visual else None,
                              return_tensors="pt", **vision)
        prompt = self.processor(text=[prompt_text], padding=True, truncation=not self.visual,
                                max_length=self.cutoff if not self.visual else None,
                                return_tensors="pt", **vision)
        labels = full["input_ids"].clone()
        prompt_length = int(prompt["attention_mask"].sum())
        labels[:, :prompt_length] = -100
        labels[full["attention_mask"] == 0] = -100
        if not torch.any(labels != -100):
            raise RuntimeError("assistant selector target was truncated")
        full["labels"] = labels
        full["sample_weight"] = torch.tensor(float(batch[0].get("sample_weight", 1.)))
        return full


def targets(model, family: str) -> list[str]:
    q3 = (".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.o_proj")
    q35 = q3 + (".linear_attn.in_proj_qkv", ".linear_attn.out_proj", ".linear_attn.in_proj_z",
                ".linear_attn.in_proj_a", ".linear_attn.in_proj_b")
    suffixes = q3 if family == "qwen3" else q35
    selected = [name for name, module in model.named_modules()
                if isinstance(module, torch.nn.Linear)
                and ".language_model.layers." in name and name.endswith(suffixes)]
    expected = 112 if family == "qwen3" else 114
    layers = {int(match.group(1)) for name in selected
              if (match := re.search(r"\.language_model\.layers\.(\d+)\.", name))}
    expected_layers = 28 if family == "qwen3" else 24
    if len(selected) != expected or len(layers) != expected_layers:
        raise RuntimeError(f"target audit failed: {len(selected)=}, {len(layers)=}")
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("qwen3", "qwen35"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--learning-rate", type=float, default=5e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--cutoff", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=94017)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--balance-revision", action="store_true")
    ap.add_argument("--visual", action="store_true")
    ap.add_argument("--max-pixels", type=int, default=250880)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    accelerator = Accelerator(mixed_precision="bf16")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        low_cpu_mem_usage=True, local_files_only=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    selected = targets(model, args.family)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
        bias="none", target_modules=selected, task_type="CAUSAL_LM",
    ))
    visual_trainable = sum(p.numel() for name, p in model.named_parameters()
                           if p.requires_grad and ".visual." in name)
    if visual_trainable:
        raise RuntimeError(f"vision parameters unexpectedly trainable: {visual_trainable}")
    data = Rows(args.train)
    loader = DataLoader(data, batch_size=1, shuffle=True, num_workers=0,
                        collate_fn=Collator(processor, args.cutoff, args.visual, args.max_pixels),
                        generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.learning_rate, weight_decay=0.01)
    world = accelerator.num_processes
    # Accelerate advances the scheduler once per data-parallel process. Size it
    # from the unsharded loader, matching the established Frontier trainers.
    scheduler_steps = len(loader) * args.epochs
    updates = math.ceil(scheduler_steps / world)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, max(1, round(scheduler_steps * args.warmup_ratio)), scheduler_steps)
    model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)
    args.output.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        trainable, total = unwrapped.get_nb_trainable_parameters()
        config = {"family": args.family, "records": len(data), "epochs": args.epochs,
                  "world_size": world, "expected_updates": updates, "learning_rate": args.learning_rate,
                  "cutoff": args.cutoff, "rank": args.rank, "target_count": len(selected),
                  "visual_inputs": args.visual, "max_pixels": args.max_pixels,
                  "trainable_parameters": trainable, "total_parameters": total,
                  "visual_trainable_parameters": visual_trainable}
        (args.output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
        print(json.dumps(config), flush=True)
    edit_token=processor.tokenizer.encode("B",add_special_tokens=False)
    assert len(edit_token)==1
    edit_token=edit_token[0]
    positive_count=sum(bool(r.get("target_edit")) for r in data.rows)
    revision_scale=len(data)/max(1,positive_count) if args.balance_revision else 1.
    if accelerator.is_main_process:
        (args.output/"LOSS_CONFIG.json").write_text(json.dumps(dict(keep_eos_supervised=False,decision_weight=.5,edit_continuation_weight=.5,revision_scale=revision_scale,scale_rule="N/N_edit" if args.balance_revision else "uniform",edit_examples=positive_count,records=len(data)))+"\n")
    started, step = time.time(), 0
    model.train()
    for epoch in range(args.epochs):
        for batch in loader:
            weight = batch.pop("sample_weight")
            labels=batch.pop("labels")
            positions=torch.where(labels[0,1:]!=-100)[0]
            outputs=model(**batch,logits_to_keep=positions)
            token_loss=torch.nn.functional.cross_entropy(outputs.logits[0].float(),labels[0,positions+1],reduction="none")
            is_edit=bool(labels[0,positions[0]+1]==edit_token)
            loss=.5*token_loss[0]
            if is_edit and len(token_loss)>1:loss=loss+.5*revision_scale*token_loss[1:].mean()
            loss=loss*weight.mean()
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            step += 1
            if accelerator.is_main_process and (step == 1 or step % 10 == 0):
                print(json.dumps({"step": step, "loss": float(loss.detach()),
                                  "lr": scheduler.get_last_lr()[0],
                                  "elapsed": time.time() - started}), flush=True)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        persistent = Path("/lustre/orion/lrn088/scratch/faisalf/models") / ("Qwen-Qwen3-VL-2B-Instruct" if args.family == "qwen3" else "Qwen-Qwen3.5-2B")
        for adapter_config in unwrapped.peft_config.values():
            adapter_config.base_model_name_or_path = str(persistent)
        unwrapped.save_pretrained(args.output, safe_serialization=True)
        processor.save_pretrained(args.output)
        (args.output / "TRAINING_COMPLETE.json").write_text(json.dumps(
            {"status": "PASS", "steps": step, "elapsed_seconds": time.time() - started}, indent=2) + "\n")
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
