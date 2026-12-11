#!/usr/bin/env python3
"""Generate B81 evidence notes on a document-separated evaluation split."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from systems.b17_qwen3vl_quote_ablation.core import image_data_url
from systems.b23_evidence_family_sft.run import post_with_retries


SYSTEM = (
    "<GROUND> Inspect the supplied document evidence and transcribe only the visible facts needed "
    "to answer the question. Preserve exact entity, row, column, panel, date, unit, condition, and "
    "comparison bindings. For a derived question, provide the source facts without calculating the "
    "final answer. Return exactly two lines: evidence: [facts] and reference: [specific visible locator]."
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-pixels", type=int, default=1_003_520)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    records = args.output / "records"
    records.mkdir(parents=True, exist_ok=True)
    for done, row in enumerate(rows, start=1):
        filename = hashlib.sha256(row["id"].encode()).hexdigest() + ".json"
        destination = records / filename
        if destination.exists():
            print(json.dumps({"done": done, "total": len(rows), "status": "cached"}), flush=True)
            continue
        content = []
        for page in row["candidate_pages"]:
            content.extend([
                {"type": "text", "text": page["id"] + ":"},
                {"type": "image_url", "image_url": {"url": image_data_url(Path(page["path"]), args.max_pixels)}},
            ])
        content.append({"type": "text", "text": "Question: " + row["question"]})
        request = {
            "model": args.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": 320,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.perf_counter()
        response = post_with_retries(args.endpoint, request)
        payload = response.json()
        choice = payload["choices"][0]
        result = {
            "id": row["id"], "dataset": row["dataset"], "document_id": row["document_id"],
            "question": row["question"], "audited_evidence": row["audited_evidence"],
            "reference_answer": row["reference_answer"], "relevant_page_ids": row["relevant_page_ids"],
            "candidate_pages": row["candidate_pages"], "arm": args.arm,
            "prediction": choice["message"]["content"].strip(),
            "generation": {"latency_seconds": time.perf_counter() - started, "usage": payload.get("usage", {}),
                           "finish_reason": choice.get("finish_reason"), "model": args.model,
                           "max_pixels_per_image": args.max_pixels, "temperature": 0},
        }
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"arm": args.arm, "done": done, "total": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
