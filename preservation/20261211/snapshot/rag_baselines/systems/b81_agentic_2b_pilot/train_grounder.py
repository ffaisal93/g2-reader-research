#!/usr/bin/env python3
"""LoRA SFT for the first B81 stage: precise visual evidence grounding."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Trainer, TrainingArguments


SYSTEM = (
    "<GROUND> Inspect the supplied document evidence and transcribe only the visible facts needed "
    "to answer the question. Preserve exact entity, row, column, panel, date, unit, condition, and "
    "comparison bindings. For a derived question, provide the source facts without calculating the "
    "final answer. Return exactly two lines: evidence: [facts] and reference: [specific visible locator]."
)


class GroundDataset(Dataset):
    def __init__(self, path: Path, views: tuple[str, ...], limit: int | None = None) -> None:
        rows = [json.loads(line) for line in path.open() if line.strip()]
        if limit is not None:
            rows = rows[:limit]
        self.items = [(row, view) for row in rows for view in views]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        row, view = self.items[index]
        pages = row["candidate_pages"]
        if view == "region":
            wanted = set(row["relevant_page_ids"])
            pages = [page for page in pages if page["id"] in wanted]
        return {
            "id": row["id"], "view": view, "question": row["question"],
            "pages": pages, "target": row["audited_evidence"],
        }


class GroundCollator:
    def __init__(self, processor) -> None:
        self.processor = processor
        self.assistant_header = processor.tokenizer(
            "<|im_start|>assistant\n", add_special_tokens=False
        ).input_ids

    @staticmethod
    def last_subsequence(sequence: list[int], pattern: list[int]) -> int:
        for index in range(len(sequence) - len(pattern), -1, -1):
            if sequence[index:index + len(pattern)] == pattern:
                return index
        raise ValueError("assistant header not found in rendered training record")

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        if len(examples) != 1:
            raise ValueError("B81 multimodal collator requires per-device batch size 1")
        example = examples[0]
        content = []
        images = []
        for page in example["pages"]:
            content.extend([
                {"type": "text", "text": f"{page['id']}:"},
                {"type": "image"},
            ])
            with Image.open(page["path"]) as image:
                images.append(image.convert("RGB"))
        content.append({"type": "text", "text": f"Question: {example['question']}"})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": content},
            {"role": "assistant", "content": [{"type": "text", "text": example["target"]}]},
        ]
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        batch = self.processor(text=[rendered], images=[images], return_tensors="pt")
        labels = batch["input_ids"].clone()
        ids = labels[0].tolist()
        start = self.last_subsequence(ids, self.assistant_header) + len(self.assistant_header)
        labels[:, :start] = -100
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return dict(batch)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model, backend="pil")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    if int(os.environ.get("RANK", "0")) == 0:
        model.print_trainable_parameters()

    train = GroundDataset(args.train, ("region", "five_page"), args.train_limit)
    validation = GroundDataset(args.validation, ("five_page",), args.validation_limit)
    training_args = TrainingArguments(
        output_dir=str(args.output),
        do_train=True,
        do_eval=True,
        max_steps=args.max_steps,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=2,
        weight_decay=0.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="no" if args.max_steps > 0 and args.max_steps <= 2 else "epoch",
        save_strategy="no",
        logging_steps=1,
        logging_first_step=True,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        ddp_find_unused_parameters=False,
        seed=81,
        data_seed=81,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=GroundCollator(processor),
    )
    result = trainer.train()
    trainer.save_model(str(args.output / "adapter"))
    if trainer.is_world_process_zero():
        processor.save_pretrained(args.output / "adapter")
        metadata = {
            "status": "TRAINED", "base_model": str(args.model),
            "train_file": str(args.train), "validation_file": str(args.validation),
            "train_examples": len(train), "validation_examples": len(validation),
            "max_steps": args.max_steps, "epochs": args.epochs,
            "metrics": result.metrics,
        }
        (args.output / "TRAINING_MANIFEST.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
