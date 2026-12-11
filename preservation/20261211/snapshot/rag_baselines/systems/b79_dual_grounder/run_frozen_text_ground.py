#!/usr/bin/env python3
"""Generate text-route grounding reports for the frozen evaluation suite."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path

import requests

from systems.b77_ground_control.ground_output import normalize_ground_record
from systems.b79_dual_grounder.build_dataset import TEXT_SYSTEM


def post(endpoint: str, payload: dict) -> dict:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            # Seven retrieved chunks can produce a long prefill and a full
            # 256-token grounding report on V100.  Five minutes proved too
            # short under concurrent load, so allow one request to finish.
            response = requests.post(endpoint, json=payload, timeout=1200)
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
    parser.add_argument("--retrieval-dir", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    selected = json.loads(args.selection.read_text())["questions"]
    selected = [
        row for index, row in enumerate(selected)
        if index % args.num_shards == args.shard_index
    ]
    retrieval = {}
    diagnostic = {}
    if args.diagnostic:
        diagnostic = {
            row["question_id"]: row
            for row in map(json.loads, args.diagnostic.read_text().splitlines())
        }
    for dataset in ("paper_tab", "spiqa", "slidevqa"):
        with (args.retrieval_dir / f"{dataset}.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                retrieval[row["question_id"]] = row["text"][:7]
    records = args.output / "records"
    records.mkdir(parents=True, exist_ok=True)

    def generate(case: dict) -> dict:
        question_id = case["question_id"]
        destination = records / f"{question_id}.json"
        if destination.exists():
            return {"question_id": question_id, "status": "cached"}
        source = (
            diagnostic[question_id]
            if question_id in diagnostic
            else json.loads((root / case["b7_record"]).read_text())
        )
        hits = retrieval[question_id]
        rendered = "\n\n".join(
            f"===== Retrieved rank {index} =====\n"
            f"document: {hit['document']}\nchunk: {hit['chunk_id']}\n{hit['text']}"
            for index, hit in enumerate(hits, 1)
        )
        prompt = f"Question: {source['question']}\n\nRetrieved textual chunks:\n{rendered}\n<ground>"
        payload = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": TEXT_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.perf_counter()
        response = post(args.endpoint, payload)
        choice = response["choices"][0]
        raw = choice["message"]["content"].strip()
        record = {
            "question_id": question_id,
            "dataset": source["dataset"],
            "question": source["question"],
            "reference_answer": source["reference_answer"],
            **normalize_ground_record(raw),
            "text_hits": hits,
            "generation": {
                "latency_seconds": time.perf_counter() - started,
                "usage": response.get("usage", {}),
                "finish_reason": choice.get("finish_reason"),
                "model": args.model,
                "reference_used_by_generation": False,
                "prompt_sha256": hashlib.sha256((TEXT_SYSTEM + prompt).encode()).hexdigest(),
            },
        }
        temporary = destination.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        return {"question_id": question_id, "status": "generated"}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(generate, selected), 1):
            print(json.dumps({"done": done, "total": len(selected), **result}), flush=True)


if __name__ == "__main__":
    main()
