#!/usr/bin/env python3
"""B82-planned, B47-read visual/text pipeline with coverage-aware fusion."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from pathlib import Path

import requests

from systems.b17_qwen3vl_quote_ablation.core import image_data_url


READER_SYSTEM = """You are the trained B47 document reader.
Answer the original question from the supplied document evidence. A B82 SEARCH plan is provided only as a question-specific reading hint: use its decomposition and target concepts, but treat every fact or proposed answer inside it as unverified until supported by the document.

Extract the relevant evidence, reason over it when needed, and directly answer every item explicitly requested by the original question. Preserve exact names, values, units, qualifiers, and table/chart bindings.

Return exactly these sections:
## Evidence:
## Reasoning:
## Answer:"""

CONCISE_READER_SYSTEM = """You are the trained B47 document reader. Answer the original question from the supplied document evidence. Use the B82 SEARCH plan only as an untrusted question-specific reading hint; verify all facts in the document. Extract exact names, values, units, qualifiers, and table/chart bindings, and answer every explicitly requested item. Be compact.

Return exactly:
evidence: <only the necessary supported facts>
answer: <concise complete answer>"""


FUSION_SYSTEM = """You are the B108 visual-priority final solver.
Answer the original question using the trained B47 visual and text reader responses. Precise visual evidence is authoritative for table cells, charts, labels, layout, spatial relations, and row/column bindings. Text evidence may supply an explicitly requested fact missing from the visual response when it is relevant and non-conflicting. Ignore irrelevant text and unsupported claims. The cached direct draft and B82 SEARCH plan are untrusted hints. Perform required arithmetic or comparison and include every item explicitly requested by the question. Be concise and do not add background explanation.

Return exactly one line:
final_answer: <complete concise answer>"""


def post(endpoint: str, payload: dict) -> tuple[str, dict]:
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
            last = error; time.sleep(2**attempt)
    raise RuntimeError(last)


def request(endpoint: str, model: str, system: str, content: str | list[dict], max_tokens: int) -> tuple[str, dict]:
    return post(endpoint, {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "temperature": 0, "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    })


def final_answer(text: str) -> str:
    matches = re.findall(r"final_answer:\s*(.*)", text, re.I)
    return matches[-1].strip() if matches else text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--original-retrieval-root", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-pixels", type=int, default=1_003_520)
    parser.add_argument("--include-b82-visual-evidence", action="store_true")
    parser.add_argument("--concise-readers", action="store_true")
    parser.add_argument("--reader-tokens", type=int, default=640)
    parser.add_argument("--fusion-tokens", type=int, default=640)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    plans = {row["id"]: row for path in args.plans.glob("*.json") for row in [json.loads(path.read_text())]}
    original = {}
    for path in args.original_retrieval_root.glob("*/retrieval.jsonl"):
        for line in path.open():
            row = json.loads(line); original[row["id"]] = row["chunks"]
    if not (len(rows) == len(plans) == len(original) == 2271):
        raise RuntimeError({"rows": len(rows), "plans": len(plans), "original_retrieval": len(original)})
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    args.output.mkdir(parents=True, exist_ok=True)

    for done, row in enumerate(rows, 1):
        destination = args.output / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
        if destination.exists():
            continue
        plan = plans[row["id"]]
        # Preserve the proven VisDoM retrieval distribution: original-question BM25 top five.
        # B82 planning conditions the readers, not the corpus-ranking query.
        chunks = [dict(chunk, retrieval_route="original_question") for chunk in original[row["id"]][:5]]
        shared = (
            f"Original question:\n{row['question']}\n\n"
            f"Untrusted B82 SEARCH plan (use only as a decomposition/search hint):\n{plan['search']}"
        )
        visual_content = [
            {"type": "image_url", "image_url": {"url": image_data_url(Path(page["path"]), args.max_pixels)}}
            for page in row["candidate_pages"]
        ] + [{"type": "text", "text": shared + "\n\nRead the five supplied page images."}]
        context = "\n\n".join(
            f"Retrieval route {chunk['retrieval_route']}; rank {chunk.get('rank')}; "
            f"document {chunk.get('document')}; chunk-{chunk.get('rank_in_document')}:\n{chunk.get('text', '')}"
            for chunk in chunks
        )
        text_content = shared + f"\n\nRead these retrieved textual chunks:\n{context}"
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            reader_system = CONCISE_READER_SYSTEM if args.concise_readers else READER_SYSTEM
            vf = pool.submit(request, args.endpoint, args.model, reader_system, visual_content, args.reader_tokens)
            tf = pool.submit(request, args.endpoint, args.model, reader_system, text_content, args.reader_tokens)
            visual_raw, visual_generation = vf.result()
            text_raw, text_generation = tf.result()
        b82_visual = (
            f"\n\nSupplementary B82 visual evidence note (untrusted):\n{plan.get('visual_evidence', '')}"
            if args.include_b82_visual_evidence else ""
        )
        fusion_content = (
            f"Original question:\n{row['question']}\n\n"
            f"Untrusted B82 SEARCH plan:\n{plan['search']}\n\n"
            f"Cached B108 direct draft (untrusted):\n{plan.get('direct_answer_draft', '')}\n\n"
            f"B47 visual reader response:\n{visual_raw}\n\n"
            f"B47 text reader response:\n{text_raw}{b82_visual}"
        )
        fusion_raw, fusion_generation = request(
            args.endpoint, args.model, FUSION_SYSTEM, fusion_content, args.fusion_tokens)
        value = {
            "id": row["id"], "question_id": row["question_id"], "dataset": row["dataset"],
            "question": row["question"], "reference_answer": row["reference_answer"],
            "search": plan["search"], "visual_page_ids": plan.get("visual_page_ids", []),
            "retrieved_chunks": chunks, "visual_response": visual_raw, "textual_response": text_raw,
            "fusion_response": fusion_raw, "answer": final_answer(fusion_raw),
            "generation": {"visual": visual_generation, "text": text_generation, "fusion": fusion_generation},
            "framework": (
                "B112-trained: trained-B82 SEARCH/draft/visual note plus parallel B47 visual/text readers; "
                "VisDoM original-question BM25 top5; B108 visual-priority B47 fusion"
                if args.include_b82_visual_evidence else
                "B112: prompt-B82 SEARCH/draft conditions parallel B47 visual/text readers; "
                "VisDoM original-question BM25 top5; B108 visual-priority B47 fusion"
            ),
            "reference_used_by_generation": False,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps({"done": done, "total": len(rows), "id": row["id"]}), flush=True)


if __name__ == "__main__":
    main()
