#!/usr/bin/env python3
"""Judge live B83 on complete1514 with the packet's frozen Qwen3.5-27B rubric."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from pathlib import Path

import requests


SYSTEM = (
    "You are a strict evaluation judge. Compare one candidate with the question and reference "
    "answer. The reference is grading information. Return one JSON object only with Boolean "
    "fields correct, factually_correct, and complete, plus a rationale of at most 12 words. "
    "Keep the entire JSON response under 80 tokens. For a final-answer "
    "candidate, correct means the answer is semantically correct and complete; factually_correct "
    "means it contains no material false claim; complete means it answers every requested part. "
    "For an evidence-report candidate, do not require it to state or calculate a derived final "
    "answer. Judge whether its stated source facts are compatible with and sufficient to derive "
    "the reference answer, and whether its reference line is nonempty and specific."
)


def parse_object(text: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        try:
            value = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            value = {}
        if not value:
            for key in ("correct", "factually_correct", "complete"):
                found = re.search(rf'"{key}"\s*:\s*(true|false)', text, re.I)
                if found:
                    value[key] = found.group(1).lower() == "true"
            if len(value) == 3:
                value["rationale"] = "trailing rationale omitted"
    for key in ("correct", "factually_correct", "complete"):
        if not isinstance(value.get(key), bool):
            raise ValueError(f"missing Boolean {key}: {text}")
    value["rationale"] = str(value.get("rationale", ""))[:1000]
    return value


def post(endpoint: str, payload: dict) -> dict:
    last = None
    for attempt in range(5):
        try:
            response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            last = error
            time.sleep(2**attempt)
    raise RuntimeError(last)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="Qwen3.5-27B")
    parser.add_argument("--arm", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    sources = [json.loads(line) for line in args.diagnostic.open() if line.strip()]
    sources = [row for index, row in enumerate(sources) if index % args.num_shards == args.shard_index]
    predictions = {}
    for path in args.predictions.glob("*.json"):
        row = json.loads(path.read_text()); predictions[row["id"]] = row
    args.output.mkdir(parents=True, exist_ok=True)

    def judge(source):
        qid = source["question_id"]
        destination = args.output / f"{args.arm}__{qid}.json"
        if destination.exists():
            return {"status": "cached", "question_id": qid}
        candidate = predictions[qid]["answer"]
        prompt = (f"Candidate type: final_answer\nArm: {args.arm}\nQuestion: {source['question']}\n"
                  f"Reference answer: {source['reference_answer']}\nCandidate:\n{candidate}")
        request = {"model": args.model,
                   "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                   "temperature": 0, "max_tokens": 128, "chat_template_kwargs": {"enable_thinking": False},
                   "response_format": {"type": "json_object"}}
        started = time.perf_counter(); payload = post(args.endpoint, request); choice = payload["choices"][0]
        raw = choice["message"]["content"].strip()
        result = {"arm": args.arm, "question_id": qid, "dataset": source["dataset"],
                  "judge": parse_object(raw), "raw_judge_output": raw,
                  "generation": {"model": args.model, "temperature": 0, "thinking": False,
                    "latency_seconds": time.perf_counter() - started, "usage": payload.get("usage", {}),
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_sha256": hashlib.sha256((SYSTEM + prompt).encode()).hexdigest()}}
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n"); temporary.replace(destination)
        return {"status": "generated", "question_id": qid}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(judge, sources), 1):
            print(json.dumps({"done": done, "total": len(sources), **result}), flush=True)


if __name__ == "__main__":
    main()
