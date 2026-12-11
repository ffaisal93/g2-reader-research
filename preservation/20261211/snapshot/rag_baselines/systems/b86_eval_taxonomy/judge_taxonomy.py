#!/usr/bin/env python3
"""Assign one taxonomy label to every complete1514 question with Qwen3.5-27B."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from pathlib import Path

import requests


PLANNING_SYSTEM = r"""
You are classifying the reasoning structure of evaluation questions.
Do not answer the question. Do not evaluate any model. Do not infer difficulty from answer length.

Choose exactly one planning_structure:

single_hop: One retrieval or reasoning step directly produces the answer. No intermediate
result determines a later retrieval.

parallel: Two or more facts are retrieved independently, then combined once through
comparison, arithmetic, counting, selection, or another terminal operation. No retrieved
fact is needed to locate another fact.

bridge: The result of one step determines what must be retrieved next. An intermediate
entity, year, category, condition, or value connects the steps.

compositional: Three or more connected reasoning steps are required, or bridge reasoning
is followed by another comparison, calculation, aggregation, or conclusion.

Priority for ambiguous cases: compositional > bridge > parallel > single_hop.
Examples:
Q: What was revenue in 2020?
{"planning_structure":"single_hop","confidence":"high","rationale":"One value is retrieved directly."}

Q: What was the difference between revenue in 2020 and 2021?
{"planning_structure":"parallel","confidence":"high","rationale":"Two independent values are retrieved and subtracted."}

Q: What was revenue in the year when employee satisfaction was highest?
{"planning_structure":"bridge","confidence":"high","rationale":"The year must be identified before its revenue is retrieved."}

Q: Find the highest-employment year, retrieve revenue for it and the previous year, then
calculate the difference.
{"planning_structure":"compositional","confidence":"high","rationale":"Selection, dependent retrieval, and calculation are connected."}

Return one JSON object only with planning_structure, confidence, and a rationale of at most
18 words. Valid confidence values are high, medium, and low.
""".strip()


CARDINALITY_SYSTEM = r"""
You are classifying how many independently gradable final answer items an evaluation
question requires. Do not answer the question. Do not evaluate any model.

Choose exactly one answer_cardinality:

single: One final answer item is required.
pair: Exactly two final answer items are required.
multiple: Three or more items are required, or the question asks for an open-ended list.

Count requested final outputs, not evidence facts, pages, intermediate steps, or arithmetic
operands. A comparison asking only for the winner is single. A calculation asking only for
the result is single. "Which model and what score?" is pair. An explanation is single unless
the question explicitly requests multiple reasons, factors, results, or conclusions. For an
open-ended list, use multiple and required_answer_count null.

Examples:
Q: What was revenue in 2020?
{"answer_cardinality":"single","required_answer_count":1,"confidence":"high","rationale":"One revenue value is requested."}

Q: Which model performed best, and what was its accuracy?
{"answer_cardinality":"pair","required_answer_count":2,"confidence":"high","rationale":"A model and its accuracy are requested."}

Q: List the three methods with the highest accuracy.
{"answer_cardinality":"multiple","required_answer_count":3,"confidence":"high","rationale":"Exactly three method names are requested."}

Q: What factors contributed to the improvement?
{"answer_cardinality":"multiple","required_answer_count":null,"confidence":"medium","rationale":"An open-ended list of factors is requested."}

Q: Why did the proposed model outperform the baseline?
{"answer_cardinality":"single","required_answer_count":1,"confidence":"high","rationale":"One explanatory response is requested."}

Return one JSON object only with answer_cardinality, required_answer_count, confidence, and
a rationale of at most 18 words. Valid confidence values are high, medium, and low.
""".strip()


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


def parse_object(text: str, taxonomy: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        value = json.loads(match.group(0)) if match else {}
    confidence = value.get("confidence")
    if confidence not in {"high", "medium", "low"}:
        raise ValueError(f"invalid confidence: {text}")
    if taxonomy == "planning":
        if value.get("planning_structure") not in {
            "single_hop", "parallel", "bridge", "compositional"
        }:
            raise ValueError(f"invalid planning label: {text}")
        return {
            "planning_structure": value["planning_structure"],
            "confidence": confidence,
            "rationale": str(value.get("rationale", ""))[:500],
        }
    cardinality = value.get("answer_cardinality")
    count = value.get("required_answer_count")
    if cardinality not in {"single", "pair", "multiple"}:
        raise ValueError(f"invalid cardinality label: {text}")
    if count is not None and (not isinstance(count, int) or isinstance(count, bool) or count < 1):
        raise ValueError(f"invalid required_answer_count: {text}")
    if cardinality == "single" and count != 1:
        raise ValueError(f"single must have count 1: {text}")
    if cardinality == "pair" and count != 2:
        raise ValueError(f"pair must have count 2: {text}")
    if cardinality == "multiple" and count is not None and count < 3:
        raise ValueError(f"multiple count must be >=3 or null: {text}")
    return {
        "answer_cardinality": cardinality,
        "required_answer_count": count,
        "confidence": confidence,
        "rationale": str(value.get("rationale", ""))[:500],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--taxonomy", choices=("planning", "cardinality"), required=True)
    parser.add_argument("--replicate", type=int, choices=range(5), required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="Qwen3.5-27B")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--smoke-per-dataset", type=int, default=0)
    parser.add_argument("--question-ids", type=Path)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.diagnostic.open() if line.strip()]
    if len(rows) != 1514 or len({row["question_id"] for row in rows}) != 1514:
        raise SystemExit("diagnostic must contain exactly 1,514 unique questions")
    if args.question_ids:
        requested = {
            line.strip() for line in args.question_ids.open() if line.strip()
        }
        rows = [row for row in rows if row["question_id"] in requested]
        found = {row["question_id"] for row in rows}
        if found != requested:
            raise SystemExit(f"question IDs not found: {sorted(requested - found)}")
    if args.smoke_per_dataset:
        selected = []
        seen = {}
        for row in rows:
            dataset = row["dataset"]
            if seen.get(dataset, 0) < args.smoke_per_dataset:
                selected.append(row)
                seen[dataset] = seen.get(dataset, 0) + 1
        rows = selected
    args.output.mkdir(parents=True, exist_ok=True)
    system = PLANNING_SYSTEM if args.taxonomy == "planning" else CARDINALITY_SYSTEM

    def judge(row: dict) -> dict:
        qid = row["question_id"]
        destination = args.output / f"{qid}.json"
        if destination.exists():
            return {"status": "cached", "question_id": qid}
        prompt = f"Question:\n{row['question']}"
        stable = int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16)
        base_seed = 86000 + args.replicate * 100000 + stable
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        first_raw = None
        last_error = None
        for turn in range(2):
            request = {
                "model": args.model,
                "messages": messages,
                "temperature": args.temperature if turn == 0 else 0,
                "seed": base_seed + turn,
                "max_tokens": 192,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object"},
            }
            started = time.perf_counter()
            payload = post(args.endpoint, request)
            choice = payload["choices"][0]
            raw = choice["message"]["content"].strip()
            try:
                annotation = parse_object(raw, args.taxonomy)
            except (ValueError, json.JSONDecodeError) as error:
                last_error = error
                if turn == 0:
                    first_raw = raw
                    messages = [
                        *messages,
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": (
                            "Your response does not match the required schema. Validation error: "
                            f"{error}. Correct that exact error and return only one valid JSON object "
                            "using exactly the required fields and allowed values."
                        )},
                    ]
                continue
            result = {
                "question_id": qid,
                "dataset": row["dataset"],
                "taxonomy": args.taxonomy,
                "replicate": args.replicate,
                "annotation": annotation,
                "raw_output": raw,
                "format_repair_used": turn == 1,
                "first_raw_output": first_raw,
                "generation": {
                    "model": args.model,
                    "temperature": args.temperature,
                    "seed": request["seed"],
                    "thinking": False,
                    "latency_seconds": time.perf_counter() - started,
                    "usage": payload.get("usage", {}),
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_sha256": hashlib.sha256((system + prompt).encode()).hexdigest(),
                },
            }
            temporary = destination.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
            temporary.replace(destination)
            return {"status": "generated", "question_id": qid}
        raise RuntimeError(f"two-turn format repair failed for {qid}: {last_error}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(judge, rows), 1):
            print(json.dumps({"done": done, "total": len(rows), **result}), flush=True)


if __name__ == "__main__":
    main()
