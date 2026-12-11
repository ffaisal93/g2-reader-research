#!/usr/bin/env python3
"""Assign corrected cardinality or terminal-operation labels with Qwen3.5-27B."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from pathlib import Path

import requests


CARDINALITY_SYSTEM = r"""
You classify how many independently gradable final answer items a question requires.
Classification only: do not answer the question and do not evaluate a model.

Choose exactly one answer_cardinality:
single: one independently gradable final answer item.
pair: exactly two independently gradable final answer items.
multiple: three or more final items, or an open-ended list.

Count requested final outputs, not evidence facts, conditions, intermediate bridge values,
arithmetic operands, pages, tables, figures, or citations. A winner-only comparison is single.
A calculation requesting only its result is single. An explanation is single unless distinct
reasons, results, or conclusions are explicitly requested. An unspecified open-ended list is
multiple with required_answer_count null.

The reference answer is supplied only to clarify what the question treats as a final answer.
Do not classify from its length or writing style. If question and reference conflict, follow
the explicit request in the question and use low confidence.

Examples:
Q: Which model performed best, and what was its accuracy?
Reference: Model B, 92.4%
{"answer_cardinality":"pair","required_answer_count":2,"confidence":"high","rationale":"A model and its accuracy are requested."}

Q: Which architecture achieved the highest performance on Fold1 and Dev?
Reference: BERT
{"answer_cardinality":"single","required_answer_count":1,"confidence":"high","rationale":"The two sets are conditions; one architecture is requested."}

Q: What factors contributed to the improvement?
Reference: Better retrieval and additional training data.
{"answer_cardinality":"multiple","required_answer_count":null,"confidence":"medium","rationale":"An open-ended list of factors is requested."}

Return one JSON object only with answer_cardinality, required_answer_count, confidence, and
a rationale of at most 18 words. Confidence must be high, medium, or low.
""".strip()


OPERATION_SYSTEM = r"""
You classify the terminal operation requested by an evaluation question.
Classification only: do not answer the question and do not evaluate a model.

Choose exactly one terminal_operation:
retrieval: read or transcribe requested information without transforming it.
comparison_selection: compare, rank, or select alternatives without deriving a new number.
arithmetic: derive a number by difference, sum, ratio, average, percentage, margin, increase,
or decrease.
counting_aggregation: count qualifying items or aggregate a collection; numeric sums are arithmetic.
verification: decide whether a proposition is true, supported, or applicable.
explanation: provide a cause, mechanism, implication, interpretation, or justification.
mixed: explicitly requested final outputs require two or more different terminal operations.

Classify the final requested operation, not intermediate retrievals. A bridge question ending
in value lookup is retrieval. Apply this priority for ambiguity:
mixed > verification > arithmetic > counting_aggregation > comparison_selection > explanation > retrieval.

Examples:
Q: What was revenue in the year satisfaction was highest?
{"terminal_operation":"retrieval","confidence":"high","rationale":"The final operation retrieves revenue after resolving the year."}

Q: Which model performed best?
{"terminal_operation":"comparison_selection","confidence":"high","rationale":"The final operation selects the best model."}

Q: What was the difference between 2020 and 2021 revenue?
{"terminal_operation":"arithmetic","confidence":"high","rationale":"The final operation subtracts two values."}

Q: Did revenue increase, and by how much?
{"terminal_operation":"mixed","confidence":"high","rationale":"The question requests verification and arithmetic outputs."}

Return one JSON object only with terminal_operation, confidence, and a rationale of at most
18 words. Confidence must be high, medium, or low.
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
    if taxonomy == "operation":
        label = value.get("terminal_operation")
        allowed = {
            "retrieval", "comparison_selection", "arithmetic", "counting_aggregation",
            "verification", "explanation", "mixed",
        }
        if label not in allowed:
            raise ValueError(f"invalid terminal operation: {text}")
        return {
            "terminal_operation": label,
            "confidence": confidence,
            "rationale": str(value.get("rationale", ""))[:500],
        }
    cardinality = value.get("answer_cardinality")
    count = value.get("required_answer_count")
    if cardinality not in {"single", "pair", "multiple"}:
        raise ValueError(f"invalid cardinality: {text}")
    if count is not None and (not isinstance(count, int) or isinstance(count, bool) or count < 1):
        raise ValueError(f"invalid required_answer_count: {text}")
    if cardinality == "single" and count != 1:
        raise ValueError(f"single requires count 1: {text}")
    if cardinality == "pair" and count != 2:
        raise ValueError(f"pair requires count 2: {text}")
    if cardinality == "multiple" and count is not None and count < 3:
        raise ValueError(f"multiple requires count >=3 or null: {text}")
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
    parser.add_argument("--taxonomy", choices=("cardinality", "operation"), required=True)
    parser.add_argument("--replicate", type=int, choices=range(5), required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="Qwen3.5-27B")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.diagnostic.open() if line.strip()]
    if len(rows) != 1514 or len({row["question_id"] for row in rows}) != 1514:
        raise SystemExit("diagnostic must contain exactly 1,514 unique questions")
    args.output.mkdir(parents=True, exist_ok=True)
    system = CARDINALITY_SYSTEM if args.taxonomy == "cardinality" else OPERATION_SYSTEM

    def judge(row: dict) -> dict:
        qid = row["question_id"]
        destination = args.output / f"{qid}.json"
        if destination.exists():
            return {"status": "cached", "question_id": qid}
        prompt = f"Question:\n{row['question']}"
        if args.taxonomy == "cardinality":
            prompt += f"\n\nReference answer:\n{row.get('reference_answer', '')}"
        stable = int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16)
        base_seed = 87000 + args.replicate * 100000 + stable
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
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
                    messages += [
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": (
                            "Correct the schema error and return one valid JSON object only. "
                            f"Validation error: {error}"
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
                "reference_used_only_for_requirement_clarification": args.taxonomy == "cardinality",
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
        raise RuntimeError(f"format repair failed for {qid}: {last_error}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(judge, rows), 1):
            print(json.dumps({"done": done, "total": len(rows), **result}), flush=True)


if __name__ == "__main__":
    main()
