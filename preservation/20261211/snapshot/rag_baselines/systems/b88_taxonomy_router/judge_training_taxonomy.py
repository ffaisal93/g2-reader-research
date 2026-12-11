#!/usr/bin/env python3
"""Label router-training questions using the frozen B87 taxonomy definitions."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from pathlib import Path

import requests

from systems.b86_eval_taxonomy.judge_taxonomy import PLANNING_SYSTEM
from systems.b87_routing_taxonomy.judge_taxonomy import CARDINALITY_SYSTEM, OPERATION_SYSTEM


ALLOWED = {
    "planning": {"single_hop", "parallel", "bridge", "compositional"},
    "cardinality": {"single", "pair", "multiple"},
    "operation": {"retrieval", "comparison_selection", "arithmetic", "counting_aggregation", "verification", "explanation", "mixed"},
}
KEY = {"planning": "planning_structure", "cardinality": "answer_cardinality", "operation": "terminal_operation"}
SYSTEMS = {"planning": PLANNING_SYSTEM, "cardinality": CARDINALITY_SYSTEM, "operation": OPERATION_SYSTEM}


def post(endpoint: str, payload: dict) -> dict:
    last = None
    for attempt in range(5):
        try:
            result = requests.post(endpoint, json=payload, timeout=900)
            result.raise_for_status()
            return result.json()
        except requests.RequestException as error:
            last = error
            time.sleep(2 ** attempt)
    raise RuntimeError(last)


def parse(raw: str, taxonomy: str) -> dict:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.S)
        value = json.loads(match.group(0)) if match else {}
    key = KEY[taxonomy]
    if value.get(key) not in ALLOWED[taxonomy]:
        raise ValueError(f"invalid {key}: {raw}")
    if value.get("confidence") not in {"high", "medium", "low"}:
        raise ValueError(f"invalid confidence: {raw}")
    result = {key: value[key], "confidence": value["confidence"], "rationale": str(value.get("rationale", ""))[:500]}
    if taxonomy == "cardinality":
        count = value.get("required_answer_count")
        expected = {"single": 1, "pair": 2}
        if value[key] in expected and count != expected[value[key]]:
            raise ValueError(f"invalid count: {raw}")
        if value[key] == "multiple" and count is not None and (not isinstance(count, int) or isinstance(count, bool) or count < 3):
            raise ValueError(f"invalid count: {raw}")
        result["required_answer_count"] = count
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--taxonomy", choices=tuple(ALLOWED), required=True)
    ap.add_argument("--replicate", type=int, choices=range(5), required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", default="Qwen3.5-27B")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.questions.open() if x.strip()]
    if len(rows) != len({x["question_id"] for x in rows}):
        raise SystemExit("duplicate question IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    system = SYSTEMS[args.taxonomy]

    def judge(row: dict) -> dict:
        qid = row["question_id"]
        destination = args.output / f"{qid}.json"
        if destination.exists():
            return {"status": "cached", "question_id": qid}
        prompt = f"Question:\n{row['question']}"
        if args.taxonomy == "cardinality":
            prompt += f"\n\nReference answer:\n{row.get('reference_answer', '')}"
        seed = 88000 + args.replicate * 100000 + int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        first_raw = None
        for turn in range(2):
            request = {"model": args.model, "messages": messages, "temperature": 0.2 if turn == 0 else 0,
                       "seed": seed + turn, "max_tokens": 192, "chat_template_kwargs": {"enable_thinking": False},
                       "response_format": {"type": "json_object"}}
            started = time.perf_counter()
            payload = post(args.endpoint, request)
            choice = payload["choices"][0]
            raw = choice["message"]["content"].strip()
            try:
                annotation = parse(raw, args.taxonomy)
            except (ValueError, json.JSONDecodeError) as error:
                if turn:
                    raise RuntimeError(f"repair failed for {qid}: {error}")
                first_raw = raw
                messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": f"Return valid JSON only. Validation error: {error}"}]
                continue
            result = {"question_id": qid, "dataset": row["dataset"], "taxonomy": args.taxonomy,
                      "replicate": args.replicate, "annotation": annotation, "raw_output": raw,
                      "format_repair_used": turn == 1, "first_raw_output": first_raw,
                      "generation": {"model": args.model, "seed": seed + turn,
                                     "latency_seconds": time.perf_counter() - started,
                                     "usage": payload.get("usage", {}), "finish_reason": choice.get("finish_reason")}}
            tmp = destination.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
            tmp.replace(destination)
            return {"status": "generated", "question_id": qid}
        raise AssertionError

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(judge, rows), 1):
            print(json.dumps({"done": done, "total": len(rows), **result}), flush=True)


if __name__ == "__main__":
    main()
