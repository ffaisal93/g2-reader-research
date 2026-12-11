#!/usr/bin/env python3
"""Answer frozen questions from B79 visual and text grounding reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

from systems.b80_evidence_fusion.build_dataset import SYSTEM


def post(endpoint: str, payload: dict) -> dict:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = requests.post(endpoint, json=payload, timeout=300)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            last_error = error
            if attempt < 2:
                time.sleep(2**attempt)
    raise RuntimeError(f"request failed: {last_error}") from last_error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--visual-records", type=Path, required=True)
    parser.add_argument("--text-records", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    selected = json.loads(args.selection.read_text())["questions"]
    diagnostic = {}
    if args.diagnostic:
        diagnostic = {
            row["question_id"]: row
            for row in map(json.loads, args.diagnostic.read_text().splitlines())
        }
    selected = [row for i, row in enumerate(selected) if i % args.num_shards == args.shard_index]
    records = args.output / "records"
    records.mkdir(parents=True, exist_ok=True)
    for done, case in enumerate(selected, 1):
        question_id = case["question_id"]
        destination = records / f"{question_id}.json"
        if destination.exists():
            print(json.dumps({"done": done, "total": len(selected), "status": "cached"}), flush=True)
            continue
        source = (
            diagnostic[question_id]
            if question_id in diagnostic
            else json.loads((root / case["b7_record"]).read_text())
        )
        visual = json.loads((args.visual_records / f"{question_id}.json").read_text())
        text = json.loads((args.text_records / f"{question_id}.json").read_text())
        prompt = (
            f"Question: {source['question']}\n\n"
            f"Visual-route evidence:\n{visual['answer']}\n\n"
            f"Text-route evidence:\n{text['answer']}"
        )
        payload = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.perf_counter()
        response = post(args.endpoint, payload)
        choice = response["choices"][0]
        record = {
            "question_id": question_id,
            "dataset": source["dataset"],
            "question": source["question"],
            "reference_answer": source["reference_answer"],
            "system": "b80_evidence_fusion",
            "answer": choice["message"]["content"].strip(),
            "visual_evidence": visual["answer"],
            "visual_ground_format_valid": visual["ground_format_valid"],
            "text_evidence": text["answer"],
            "text_ground_format_valid": text["ground_format_valid"],
            "generation": {
                "latency_seconds": time.perf_counter() - started,
                "usage": response.get("usage", {}),
                "finish_reason": choice.get("finish_reason"),
                "model": args.model,
                "reference_used_by_generation": False,
                "prompt_sha256": hashlib.sha256((SYSTEM + prompt).encode()).hexdigest(),
            },
        }
        destination.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"done": done, "total": len(selected), "question_id": question_id}), flush=True)


if __name__ == "__main__":
    main()
