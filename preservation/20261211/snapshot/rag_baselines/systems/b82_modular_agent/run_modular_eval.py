#!/usr/bin/env python3
"""Execute the five-stage modular agent on the sealed B81 evaluation split."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from systems.b17_qwen3vl_quote_ablation.core import image_data_url
from systems.b23_evidence_family_sft.run import post_with_retries
from systems.b82_modular_agent.build_datasets import PROMPTS


def request(endpoint: str, model: str, system: str, content: str | list[dict], max_tokens: int) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "temperature": 0, "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.perf_counter()
    response = post_with_retries(endpoint, payload).json()
    choice = response["choices"][0]
    return choice["message"]["content"].strip(), {
        "latency_seconds": time.perf_counter() - started, "usage": response.get("usage", {}),
        "finish_reason": choice.get("finish_reason"), "model": model,
    }


def visual_content(pages: list[dict], tail: str, max_pixels: int) -> list[dict]:
    content = []
    for page in pages:
        content.extend([
            {"type": "text", "text": page["id"] + ":"},
            {"type": "image_url", "image_url": {"url": image_data_url(Path(page["path"]), max_pixels)}},
        ])
    content.append({"type": "text", "text": tail})
    return content


def parse_page_ids(text: str, available: list[str]) -> list[str]:
    mentioned = {x.lower() for x in re.findall(r"\bimage_[1-5]\b", text, re.I)}
    return [page_id for page_id in available if page_id.lower() in mentioned]


def parse_questions(text: str) -> list[str]:
    lines = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        if cleaned and cleaned.lower() != "reading_questions:" and cleaned.endswith("?"):
            lines.append(cleaned)
    return lines[:6]


def final_answer(text: str) -> str:
    matches = re.findall(r"final_answer:\s*(.+)", text, re.I)
    return matches[-1].strip() if matches else text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-pixels", type=int, default=1_003_520)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    records = args.output / "records"
    records.mkdir(parents=True, exist_ok=True)
    for done, row in enumerate(rows, 1):
        destination = records / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
        if destination.exists():
            print(json.dumps({"done": done, "total": len(rows), "status": "cached"}), flush=True)
            continue
        stages = {}
        search, stages["search"] = request(
            args.endpoint, "search", PROMPTS["search"], f"Original question: {row['question']}", 160)
        locate_tail = f"Original question: {row['question']}\nEvidence request: {search}"
        locate, stages["locate"] = request(
            args.endpoint, "locate", PROMPTS["locate"],
            visual_content(row["candidate_pages"], locate_tail, args.max_pixels), 192)
        available = [page["id"] for page in row["candidate_pages"]]
        selected_ids = parse_page_ids(locate, available)
        if not selected_ids:
            selected_ids = available
        selected_pages = [page for page in row["candidate_pages"] if page["id"] in selected_ids]
        ask_tail = f"Original question: {row['question']}\nSelected locations: {locate}"
        ask, stages["ask"] = request(
            args.endpoint, "ask", PROMPTS["ask"], visual_content(selected_pages, ask_tail, args.max_pixels), 256)
        questions = parse_questions(ask) or [row["question"]]
        evidence = []
        stages["ground"] = []
        for reading_question in questions:
            ground, metadata = request(
                args.endpoint, "ground", PROMPTS["ground"],
                visual_content(selected_pages, f"Question: {reading_question}", args.max_pixels), 320)
            evidence.append(ground)
            stages["ground"].append({"question": reading_question, **metadata})
        solve_input = f"Original question: {row['question']}\nVerified evidence notes:\n" + "\n\n".join(evidence)
        solve, stages["solve"] = request(args.endpoint, "solve", PROMPTS["solve"], solve_input, 384)
        result = {
            "id": row["id"], "dataset": row["dataset"], "document_id": row["document_id"],
            "question": row["question"], "reference_answer": row["reference_answer"],
            "candidate_pages": row["candidate_pages"], "relevant_page_ids": row["relevant_page_ids"],
            "search": search, "locate": locate, "predicted_page_ids": selected_ids,
            "ask": ask, "reading_questions": questions, "evidence_notes": evidence,
            "solve_response": solve, "answer": final_answer(solve), "generation": stages,
            "reference_used_by_generation": False,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps({"done": done, "total": len(rows), "id": row["id"]}), flush=True)


if __name__ == "__main__":
    main()
