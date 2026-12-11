#!/usr/bin/env python3
"""Run answer-only deployment inference on the frozen B47 development set."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

from systems.b17_qwen3vl_quote_ablation.core import image_data_url
from systems.b23_evidence_family_sft.run import SYSTEM, post_with_retries


def select_cases(cases: list[dict], selection: dict | None) -> list[dict]:
    """Keep the diagnostic order while applying an optional ID manifest."""
    if selection is None:
        return cases
    wanted = {row["question_id"] for row in selection["questions"]}
    return [row for row in cases if row["question_id"] in wanted]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--system-prompt-file", type=Path)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-pixels", type=int, default=1_003_520)
    args = parser.parse_args()

    cases = [json.loads(line) for line in args.diagnostic.read_text().splitlines() if line.strip()]
    selection = json.loads(args.selection.read_text()) if args.selection else None
    cases = select_cases(cases, selection)
    cases = [row for index, row in enumerate(cases) if index % args.num_shards == args.shard_index]
    system = args.system_prompt_file.read_text().strip() if args.system_prompt_file else SYSTEM
    records = args.output / "records"
    records.mkdir(parents=True, exist_ok=True)
    for done, case in enumerate(cases, start=1):
        destination = records / f"{case['question_id']}.json"
        if destination.exists():
            print(json.dumps({"done": done, "total": len(cases), "status": "cached"}), flush=True)
            continue
        content = []
        for page, image_path in enumerate(case["image_paths"]):
            content.extend(
                [
                    {"type": "text", "text": f"Page {page}:"},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url(Path(image_path), args.max_pixels)},
                    },
                ]
            )
        content.append({"type": "text", "text": f"Question: {case['question']}"})
        request = {
            "model": args.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.perf_counter()
        response = post_with_retries(args.endpoint, request)
        payload = response.json()
        choice = payload["choices"][0]
        result = {
            "question_id": case["question_id"],
            "dataset": case["dataset"],
            "question": case["question"],
            "reference_answer": case["reference_answer"],
            "system": args.arm,
            "answer": choice["message"]["content"].strip(),
            "generation": {
                "latency_seconds": time.perf_counter() - started,
                "usage": payload.get("usage", {}),
                "finish_reason": choice.get("finish_reason"),
                "model": args.model,
                "backend": "vllm",
                "temperature": 0,
                "thinking": False,
                "images": 5,
                "max_pixels_per_image": args.max_pixels,
                "image_paths": case["image_paths"],
                "prompt_sha256": hashlib.sha256((system + case["question"]).encode()).hexdigest(),
                "reference_used_by_generation": False,
            },
        }
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"arm": args.arm, "done": done, "total": len(cases)}), flush=True)


if __name__ == "__main__":
    main()
