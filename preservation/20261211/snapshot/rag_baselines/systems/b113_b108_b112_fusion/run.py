#!/usr/bin/env python3
"""Fuse B108's planned answer with cached B112 B47 reader evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import requests


SYSTEM = """You are the final visual-priority solver for a planned multimodal document QA system.

You receive:
- the original question;
- B108's planned answer, produced using question-specific B82 planning;
- a trained B47 visual reader response;
- a trained B47 text reader response;
- an earlier B112 fusion answer.

Use B108's planned answer as a serious candidate, not merely an untrusted draft. Preserve it when it directly answers every requested item and the document evidence does not clearly contradict it. The visual and text B47 responses are correlated readers, so agreement between them is not by itself proof that B108 is wrong.

Correct B108 only when precise document evidence clearly identifies a different answer or supplies a requested missing item. Precise visual evidence is authoritative for table cells, chart values, labels, layout, and row/column bindings. Text may supply explicit non-conflicting narrative facts. Ignore irrelevant retrieval. Include every requested item, perform required arithmetic or comparison, and remain concise.

Return exactly one line:
final_answer: <answer>"""


def load(path: Path) -> dict[str, dict]:
    values = {}
    for source in path.glob("*.json"):
        row = json.loads(source.read_text()); values[row["id"]] = row
    return values


def request(endpoint: str, model: str, prompt: str) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 384,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last = None
    for attempt in range(5):
        try:
            started = time.perf_counter(); response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status(); value = response.json(); choice = value["choices"][0]
            return choice["message"]["content"].strip(), {
                "latency_seconds": time.perf_counter() - started,
                "usage": value.get("usage", {}), "finish_reason": choice.get("finish_reason"),
            }
        except requests.RequestException as error:
            last = error; time.sleep(2**attempt)
    raise RuntimeError(last)


def answer(text: str) -> str:
    found = re.findall(r"final_answer:\s*(.*)", text, re.I)
    return found[-1].strip() if found else text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b112", type=Path, required=True)
    parser.add_argument("--b108", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    b112, b108 = load(args.b112), load(args.b108)
    if set(b112) - set(b108):
        raise RuntimeError((len(b112), len(b108), len(set(b112) - set(b108))))
    selected = set(b112)
    if args.manifest:
        selected &= {row["id"] for row in json.loads(args.manifest.read_text())}
    ids = [qid for index, qid in enumerate(sorted(selected)) if index % args.num_shards == args.shard_index]
    args.output.mkdir(parents=True, exist_ok=True)
    for done, qid in enumerate(ids, 1):
        source, planned = b112[qid], b108[qid]
        destination = args.output / (hashlib.sha256(qid.encode()).hexdigest() + ".json")
        if destination.exists():
            continue
        prompt = (
            f"Original question:\n{source['question']}\n\n"
            f"B108 planned answer:\n{planned['answer']}\n\n"
            f"B47 visual reader response:\n{source['visual_response']}\n\n"
            f"B47 text reader response:\n{source['textual_response']}\n\n"
            f"Earlier B112 fusion answer:\n{source['answer']}"
        )
        raw, generation = request(args.endpoint, args.model, prompt)
        value = {
            **source, "answer": answer(raw), "b108_planned_answer": planned["answer"],
            "b113_fusion_response": raw,
            "generation": {**source.get("generation", {}), "b113_fusion": generation},
            "framework": "B113: B108 planned candidate + cached B112 B47 visual/text evidence + visual-priority B47 fusion",
            "reference_used_by_generation": False,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps({"done": done, "total": len(ids), "id": qid}), flush=True)


if __name__ == "__main__":
    main()
