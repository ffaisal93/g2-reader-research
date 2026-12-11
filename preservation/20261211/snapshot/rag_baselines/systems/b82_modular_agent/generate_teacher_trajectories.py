#!/usr/bin/env python3
"""Generate SEARCH/LOCATE/ASK/SOLVE supervision from sealed training-side evidence."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from pathlib import Path

import requests


SYSTEM = """You create supervised document-agent trajectories from verified training data.
Return one JSON object only with:
location_question: a concise evidence-need rewrite that preserves every condition but does not answer;
locations: a list of {page_id, object} using only the supplied relevant page IDs;
reading_questions: 1-6 minimal atomic questions needed to read all supporting facts, without answers;
solve_response: concise reasoning over the verified evidence followed by `final_answer: ...`.
Never introduce facts absent from the verified evidence/reference. Preserve requested units and every answer part.
Keep location_question under 40 words, each reading question under 25 words, and solve_response under 100 words."""


def parse(raw: str, allowed: set[str], question: str, reference_answer: str) -> dict:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.S)
        try:
            value = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            value = {}
    if not isinstance(value.get("location_question"), str) or not value["location_question"].strip():
        value["location_question"] = question
    locations = value.get("locations")
    if isinstance(locations, dict):
        locations = [locations]
    if not isinstance(locations, list):
        locations = []
    normalized_locations = []
    for location in locations:
        if isinstance(location, str):
            page = next((page_id for page_id in allowed if page_id.lower() in location.lower()), None)
            if page:
                normalized_locations.append({"page_id": page, "object": location})
        elif isinstance(location, dict) and location.get("page_id") in allowed:
            normalized_locations.append({"page_id": location["page_id"], "object": str(location.get("object") or "relevant visible region")})
    if not normalized_locations:
        normalized_locations = [{"page_id": page_id, "object": "relevant visible region"} for page_id in sorted(allowed)]
    value["locations"] = normalized_locations
    questions = value.get("reading_questions")
    if isinstance(questions, str):
        questions = [line.strip(" -*0123456789.)") for line in questions.splitlines() if line.strip()]
    if not isinstance(questions, list):
        questions = []
    questions = [str(x).strip() for x in questions if str(x).strip()][:6]
    value["reading_questions"] = questions or [question]
    if not isinstance(value.get("solve_response"), str) or "final_answer:" not in value["solve_response"].lower():
        reasoning = str(value.get("solve_response") or "The verified evidence supports the answer.").strip()
        value["solve_response"] = f"{reasoning}\nfinal_answer: {reference_answer}"
    return value


def post(endpoint: str, request: dict) -> dict:
    last = None
    for attempt in range(5):
        try:
            response = requests.post(endpoint, json=request, timeout=900)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            last = error
            time.sleep(2**attempt)
    raise RuntimeError(last)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="Qwen3.5-27B")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    rows = []
    for split in ("train", "validation"):
        for line in (args.pilot / f"{split}.jsonl").open():
            row = json.loads(line)
            row["trajectory_split"] = split
            rows.append(row)
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    records = args.output / "records"
    records.mkdir(parents=True, exist_ok=True)

    def generate(row: dict) -> dict:
        key = hashlib.sha256(row["id"].encode()).hexdigest()
        destination = records / f"{key}.json"
        if destination.exists():
            return json.loads(destination.read_text())
        prompt = (
            f"Question: {row['question']}\nRelevant page IDs: {json.dumps(row['relevant_page_ids'])}\n"
            f"Verified evidence report:\n{row['audited_evidence']}\nReference answer: {row['reference_answer']}"
        )
        request = {
            "model": args.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        started = time.perf_counter()
        raw = post(args.endpoint, request)["choices"][0]["message"]["content"].strip()
        trajectory = parse(raw, set(row["relevant_page_ids"]), row["question"], row["reference_answer"])
        result = {
            "id": row["id"], "dataset": row["dataset"], "split": row["trajectory_split"],
            "teacher_model": args.model, "teacher_prompt": SYSTEM, "raw_teacher_output": raw,
            "trajectory": trajectory, "latency_seconds": time.perf_counter() - started,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        return result

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(generate, rows), 1):
            results.append(result)
            print(json.dumps({"done": done, "total": len(rows), "id": result["id"]}), flush=True)
    expected = 350 // args.num_shards + (1 if args.shard_index < 350 % args.num_shards else 0)
    summary = {"status": "PASS" if len(results) == expected else "FAIL", "records": len(results),
               "expected": expected, "shard_index": args.shard_index, "num_shards": args.num_shards,
               "model": args.model}
    (args.output / f"SHARD_{args.shard_index}_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
