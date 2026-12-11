#!/usr/bin/env python3
"""Coverage-aware final solve over frozen B108 evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import requests


SYSTEM = """You are the final coverage-aware adjudicator for document question answering.

Evidence policy:
1. Precise visual evidence is authoritative for table cells, chart values, labels, row/column bindings, layout, and spatial relations.
2. Textual evidence may add prose context or requested facts absent from the visual note when it does not conflict with precise visual evidence.
3. Ignore textual evidence marked `not found`, irrelevant text, and unsupported interpretations.
4. The direct draft is untrusted and may be incomplete.

Required procedure:
- Decompose the question into every requested answer slot. Conjunctions, comparisons, plural nouns, multiple entities, start/end points, names with values, and requested explanations create separate slots.
- Fill every slot from supported evidence. Preserve the entity-value and row-column associations.
- Check that the final answer contains every filled slot and all qualifiers explicitly requested by the question.
- Do not omit a requested companion item merely to make the answer shorter.
- Do not add unsupported facts.

Return two lines only:
coverage_check: <compact semicolon-separated list of requested slots and supported values>
final_answer: <one concise but complete answer>"""


def request(endpoint: str, model: str, prompt: str) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last = None
    for attempt in range(5):
        try:
            started = time.perf_counter()
            response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status()
            value = response.json(); choice = value["choices"][0]
            return choice["message"]["content"].strip(), {
                "latency_seconds": time.perf_counter() - started,
                "usage": value.get("usage", {}), "finish_reason": choice.get("finish_reason"),
            }
        except requests.RequestException as error:
            last = error; time.sleep(2 ** attempt)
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
            text_evidence = "DISCARDED: textual route returned `not found`."
        prompt = (
            f"Question:\n{row['question']}\n\n"
            f"Untrusted direct draft:\n{row.get('direct_answer_draft', '')}\n\n"
            f"Primary visual evidence from pages {row.get('visual_page_ids', [])}:\n{row.get('visual_evidence', '')}\n\n"
            f"Supplementary textual evidence:\n{text_evidence}"
        )
        raw, generation = request(args.endpoint, args.model, prompt)
        value = {
            **row, "answer": final_answer(raw), "solve_response": raw,
            "generation": {**row.get("generation", {}), "b111_coverage_solve": generation},
            "framework": "B111 B108 shared SEARCH/evidence + Q35-B47 coverage-aware solve",
            "reference_used_by_generation": False,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps({"done": done, "total": len(paths), "id": row["id"]}), flush=True)


if __name__ == "__main__":
    main()
