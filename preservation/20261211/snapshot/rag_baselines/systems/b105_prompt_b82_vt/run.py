#!/usr/bin/env python3
"""Prompt-only provenance-aware fusion of B82 visual and BM25 text evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import requests


SYSTEM = """You are the final evidence adjudicator for document question answering.
The direct draft and both evidence notes may be incomplete or wrong. Produce the answer supported by the strongest evidence.

Rules:
1. Answer every item explicitly requested by the question and preserve the requested answer cardinality.
2. Treat agreement between independent visual and textual evidence as strong support.
3. Prefer visual evidence for table cells, chart values, row/column associations, and spatial relations.
4. Prefer textual evidence for definitions, prose explanations, and exact narrative statements.
5. If only one evidence route supports a claim, use it when it directly answers the question.
6. Never copy an unsupported claim from the direct draft.
7. Perform required comparison, counting, or arithmetic from the supported facts.
8. Return exactly one line beginning with `final_answer:`. Do not include analysis or any other text."""


def request(endpoint: str, model: str, prompt: str) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 384,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last: Exception | None = None
    for attempt in range(5):
        try:
            started = time.perf_counter()
            response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status()
            value = response.json()
            choice = value["choices"][0]
            return choice["message"]["content"].strip(), {
                "latency_seconds": time.perf_counter() - started,
                "usage": value.get("usage", {}),
                "finish_reason": choice.get("finish_reason"),
            }
        except requests.RequestException as error:
            last = error
            time.sleep(2**attempt)
    raise RuntimeError(last)


def final_answer(text: str) -> str:
    matches = re.findall(r"final_answer:\s*(.*)", text, re.I)
    return matches[-1].strip() if matches else text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    args.output.mkdir(parents=True, exist_ok=True)
    for done, row in enumerate(rows, 1):
        destination = args.output / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
        if destination.exists():
            continue
        sources = "; ".join(
            f"Rank {source['rank']}, document {source['document']}, chunk-{source['chunk']}"
            for source in row["text_sources"]
        )
        prompt = (
            f"Question:\n{row['question']}\n\n"
            f"Direct answer draft (untrusted):\n{row['direct_answer_draft']}\n\n"
            f"Visual evidence from selected pages {row['visual_page_ids']}:\n{row['visual_evidence']}\n\n"
            f"Textual evidence extracted from BM25 chunks:\n{row['text_evidence']}\n\n"
            f"Textual source identifiers:\n{sources}"
        )
        raw, generation = request(args.endpoint, args.model, prompt)
        value = {
            **row,
            "answer": final_answer(raw),
            "solve_response": raw,
            "generation": generation,
            "framework": "prompt-only B82 visual evidence + BM25 text evidence + guarded Qwen3-2B solve",
            "reference_used_by_generation": False,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps({"done": done, "total": len(rows), "id": row["id"]}), flush=True)


if __name__ == "__main__":
    main()
