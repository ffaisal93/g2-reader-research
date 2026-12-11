#!/usr/bin/env python3
"""Re-solve cached B107 evidence with VisDoM-style visual priority."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import requests


SYSTEM = """You are the final adjudicator for document question answering.

Evidence priority follows the VisDoM fusion policy:
1. The visual route is the primary evidence source. When visual and textual evidence conflict, trust precise visual evidence, especially table cells, chart values, labels, row/column bindings, layout, and spatial relations.
2. Textual evidence is supplementary. Use it when it agrees with the visual route, supplies a prose fact absent from the visual note, or the visual route clearly declines to answer.
3. Completely ignore textual evidence marked `not found`, evidence that does not contain the facts requested by the question, and unsupported textual interpretations of charts or tables.
4. The direct draft is untrusted. Use it only when supported by the evidence.
5. Answer every requested item, preserve answer cardinality, and perform required arithmetic, counting, comparison, or synthesis.

Return exactly one line beginning with `final_answer:` and no other text."""


def request(endpoint: str, model: str, prompt: str) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 384,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last = None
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
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()

    paths = sorted(args.input.glob("*.json"))
    paths = [path for index, path in enumerate(paths) if index % args.num_shards == args.shard_index]
    args.output.mkdir(parents=True, exist_ok=True)
    for done, path in enumerate(paths, 1):
        row = json.loads(path.read_text())
        destination = args.output / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
        if destination.exists():
            continue
        text_evidence = row.get("text_evidence", "")
        if re.search(r"evidence:\s*(?:\[\s*)?not found", text_evidence, re.I):
            text_evidence = "DISCARDED: the textual route returned `not found`."
        prompt = (
            f"Question:\n{row['question']}\n\n"
            f"Direct answer draft (untrusted):\n{row['direct_answer_draft']}\n\n"
            f"PRIMARY visual evidence from selected pages {row['visual_page_ids']}:\n{row['visual_evidence']}\n\n"
            f"SUPPLEMENTARY textual evidence:\n{text_evidence}"
        )
        raw, generation = request(args.endpoint, args.model, prompt)
        value = {
            **row,
            "answer": final_answer(raw),
            "solve_response": raw,
            "generation": {**row.get("generation", {}), "visual_priority_solve": generation},
            "framework": "B107 shared SEARCH + VisDoM-style visual-priority guarded solve",
            "reference_used_by_generation": False,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps({"done": done, "total": len(paths), "id": row["id"]}), flush=True)


if __name__ == "__main__":
    main()
