#!/usr/bin/env python3
"""Generate B78 grounding records for a shard of the frozen 150 suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

from systems.b17_qwen3vl_quote_ablation.core import image_data_url
from systems.b77_ground_control.ground_output import normalize_ground_record
from systems.b78_visual_grounder.build_ground_only import SYSTEM


def post(endpoint: str, payload: dict) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last_error = error
            if attempt < 2:
                time.sleep(2**attempt)
    raise RuntimeError(f"request failed: {last_error}") from last_error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-pixels", type=int, default=1_003_520)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    selected = json.loads(args.selection.read_text())["questions"]
    diagnostic = {}
    if args.diagnostic:
        diagnostic = {
            row["question_id"]: row
            for row in map(json.loads, args.diagnostic.read_text().splitlines())
        }
    selected = [row for index, row in enumerate(selected) if index % args.num_shards == args.shard_index]
    records = args.output / "records"
    records.mkdir(parents=True, exist_ok=True)

    for done, case in enumerate(selected, 1):
        destination = records / f"{case['question_id']}.json"
        if destination.exists():
            print(json.dumps({"done": done, "total": len(selected), "status": "cached"}), flush=True)
            continue
        source = (
            diagnostic[case["question_id"]]
            if case["question_id"] in diagnostic
            else json.loads((root / case["b7_record"]).read_text())
        )
        source_paths = source.get("image_paths") or source["stages"]["visual"]["provenance"]["image_paths"]
        paths = [Path(path) for path in source_paths]
        content: list[dict] = []
        for page, path in enumerate(paths, 1):
            content.extend([
                {"type": "text", "text": f"Image {page}:"},
                {"type": "image_url", "image_url": {"url": image_data_url(path, args.max_pixels)}},
            ])
        content.append({"type": "text", "text": f"Question: {source['question']}\n<ground>"})
        payload = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": content},
            ],
            "temperature": 0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.perf_counter()
        response = post(args.endpoint, payload).json()
        choice = response["choices"][0]
        raw = choice["message"]["content"].strip()
        record = {
            "question_id": source["question_id"],
            "dataset": source["dataset"],
            "question": source["question"],
            "reference_answer": source["reference_answer"],
            **normalize_ground_record(raw),
            "generation": {
                "latency_seconds": time.perf_counter() - started,
                "usage": response.get("usage", {}),
                "finish_reason": choice.get("finish_reason"),
                "model": args.model,
                "temperature": 0,
                "thinking": False,
                "max_tokens": 256,
                "image_paths": [str(path) for path in paths],
                "prompt_sha256": hashlib.sha256((SYSTEM + source["question"] + "<ground>").encode()).hexdigest(),
                "reference_used_by_generation": False,
            },
        }
        destination.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"done": done, "total": len(selected), "dataset": source["dataset"]}), flush=True)


if __name__ == "__main__":
    main()
