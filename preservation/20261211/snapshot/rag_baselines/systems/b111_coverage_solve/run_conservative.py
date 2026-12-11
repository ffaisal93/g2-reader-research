#!/usr/bin/env python3
"""Minimal B108 answer repair: preserve complete drafts; patch only missing slots."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import requests


SYSTEM = """You are a conservative final-answer checker for document question answering.

The current answer was produced by an existing B108 visual-priority system. Preserve it exactly when it already answers every item explicitly requested by the question and is not contradicted by stronger evidence.

Change the current answer only when:
- the question clearly requests multiple items and one or more are absent; or
- precise evidence directly contradicts a specific part.

When a change is necessary, make the smallest possible edit:
- add only the missing requested item and its necessary qualifier;
- replace only a contradicted value;
- do not add explanations, background, percentages, units, or facts that were not requested;
- do not rewrite an already complete answer for style;
- visual evidence is authoritative for cells, values, labels, layout, and row/column bindings;
- text may supply a missing fact only when it is explicit and non-conflicting;
- ignore text marked `not found` or irrelevant.

Return exactly one line:
final_answer: <preserved or minimally repaired answer>"""


def request(endpoint: str, model: str, prompt: str) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last = None
    for attempt in range(5):
        try:
            started = time.perf_counter()
            response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status(); value = response.json(); choice = value["choices"][0]
            return choice["message"]["content"].strip(), {
                "latency_seconds": time.perf_counter() - started,
                "usage": value.get("usage", {}), "finish_reason": choice.get("finish_reason"),
            }
        except requests.RequestException as error:
            last = error; time.sleep(2**attempt)
    raise RuntimeError(last)


def answer(text: str) -> str:
    matches = re.findall(r"final_answer:\s*(.*)", text, re.I)
    return matches[-1].strip() if matches else text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    paths = sorted(args.input.glob("*.json"))
    paths = [path for i, path in enumerate(paths) if i % args.num_shards == args.shard_index]
    args.output.mkdir(parents=True, exist_ok=True)
    for done, path in enumerate(paths, 1):
        row = json.loads(path.read_text())
        destination = args.output / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
        if destination.exists():
            continue
        prompt = (
            f"Question:\n{row['question']}\n\n"
            f"Current B108 answer:\n{row['answer']}\n\n"
            f"Primary visual evidence:\n{row.get('visual_evidence', '')}\n\n"
            f"Supplementary text evidence:\n{row.get('text_evidence', '')}"
        )
        raw, generation = request(args.endpoint, args.model, prompt)
        value = {
            **row, "answer": answer(raw), "conservative_repair_response": raw,
            "generation": {**row.get("generation", {}), "conservative_repair": generation},
            "framework": "B108 unchanged except conservative B47 missing-slot repair",
            "reference_used_by_generation": False,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps({"done": done, "total": len(paths), "id": row["id"]}), flush=True)


if __name__ == "__main__":
    main()
