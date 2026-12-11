#!/usr/bin/env python3
"""Run generic text grounding and guarded solve over shared B82 SEARCH retrieval."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import requests


TEXT_SYSTEM = """You are a textual evidence grounder. Inspect only the supplied retrieved chunks and extract the exact facts needed by the evidence request. Preserve names, values, dates, units, conditions, and comparison bindings. Do not produce a final answer and do not perform the terminal calculation. Return exactly two lines:
evidence: [supported facts, or `not found`]
reference: [rank, document identifier, and chunk identifier for each supporting fact]"""

SOLVE_SYSTEM = """You are the final evidence adjudicator for document question answering. The direct draft and both evidence notes may be incomplete or wrong.
Answer every requested item using the strongest supported evidence. Treat visual/text agreement as strong support. Prefer visual evidence for table cells, chart values, row/column associations, and spatial relations. Prefer textual evidence for prose explanations and exact narrative statements. Use a single supported route when the other is missing. Never copy unsupported claims from the direct draft. Perform required comparison, counting, or arithmetic. Return exactly one line beginning with `final_answer:` and no other text."""

VISUAL_PRIORITY_SYSTEM = """You are the final adjudicator for document question answering.
The visual route is the primary evidence source. When visual and textual evidence conflict, trust precise visual evidence, especially table cells, chart values, labels, row/column bindings, layout, and spatial relations. Textual evidence is supplementary: use it only when it agrees with visual evidence, supplies a prose fact absent from the visual note, or the visual route clearly declines. Completely ignore text marked `not found`, text lacking the requested facts, and unsupported textual interpretations of charts or tables. The direct draft is untrusted. Answer every requested item, preserve answer cardinality, and perform required arithmetic, counting, comparison, or synthesis. Return exactly one line beginning with `final_answer:` and no other text."""


def request(endpoint: str, model: str, system: str, content: str, max_tokens: int) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last: Exception | None = None
    for attempt in range(5):
        try:
            started = time.perf_counter()
            response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status()
            value = response.json(); choice = value["choices"][0]
            return choice["message"]["content"].strip(), {
                "latency_seconds": time.perf_counter() - started,
                "usage": value.get("usage", {}),
                "finish_reason": choice.get("finish_reason"),
            }
        except requests.RequestException as error:
            last = error; time.sleep(2**attempt)
    raise RuntimeError(last)


def final_answer(text: str) -> str:
    matches = re.findall(r"final_answer:\s*(.*)", text, re.I)
    return matches[-1].strip() if matches else text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--text-endpoint")
    parser.add_argument("--text-model")
    parser.add_argument("--solve-endpoint")
    parser.add_argument("--solve-model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--visual-priority", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    retrieval = {row["id"]: row for line in args.retrieval.open() for row in [json.loads(line)]}
    if len(rows) != 2271 or len(retrieval) != 2271:
        raise RuntimeError((len(rows), len(retrieval)))
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    args.output.mkdir(parents=True, exist_ok=True)
    for done, row in enumerate(rows, 1):
        destination = args.output / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
        if destination.exists():
            continue
        chunks = retrieval[row["id"]]["chunks"]
        context = "\n\n".join(
            f"Rank {chunk['rank']}, document {chunk['document']}, chunk-{chunk['rank_in_document']}:\n{chunk['text']}"
            for chunk in chunks
        )
        text_prompt = (
            f"Original question:\n{row['question']}\n\n"
            f"Evidence request generated by B82 SEARCH:\n{row['search']}\n\n"
            f"Retrieved chunks:\n{context}"
        )
        text_evidence, text_generation = request(
            args.text_endpoint or args.endpoint, args.text_model or args.model, TEXT_SYSTEM, text_prompt, 384
        )
        solve_prompt = (
            f"Question:\n{row['question']}\n\n"
            f"Direct answer draft (untrusted):\n{row['direct_answer_draft']}\n\n"
            f"Visual evidence from selected pages {row['visual_page_ids']}:\n{row['visual_evidence']}\n\n"
            f"Textual evidence retrieved with the same B82 SEARCH request:\n{text_evidence}"
        )
        solve_system = VISUAL_PRIORITY_SYSTEM if args.visual_priority else SOLVE_SYSTEM
        solve, solve_generation = request(
            args.solve_endpoint or args.endpoint, args.solve_model or args.model, solve_system, solve_prompt, 384
        )
        value = {
            **row,
            "retrieved_chunks": chunks,
            "text_evidence": text_evidence,
            "answer": final_answer(solve),
            "solve_response": solve,
            "generation": {"text_ground": text_generation, "solve": solve_generation},
            "framework": (
                "shared B82 SEARCH -> visual locate and BM25; generic text ground + VisDoM-style visual-priority solve"
                if args.visual_priority else
                "shared B82 SEARCH -> visual locate and BM25; generic prompt text ground + guarded Qwen3-2B solve"
            ),
            "reference_used_by_generation": False,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps({"done": done, "total": len(rows), "id": row["id"]}), flush=True)


if __name__ == "__main__":
    main()
