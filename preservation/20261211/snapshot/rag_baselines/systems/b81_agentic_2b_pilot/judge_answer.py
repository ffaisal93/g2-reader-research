#!/usr/bin/env python3
"""Judge B47/B81 final answers and report paired retention gains and losses."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import requests


SYSTEM = (
    "You are a strict final-answer judge. Compare a candidate answer with the question and reference "
    "answer. Return one JSON object only with Boolean fields correct, factually_correct, and complete, "
    "plus a rationale of at most 16 words. correct means semantically correct and complete; "
    "factually_correct means no material false claim; complete means every requested part is answered."
)


def parse(text: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        value = json.loads(match.group(0)) if match else {}
    for key in ("correct", "factually_correct", "complete"):
        if not isinstance(value.get(key), bool):
            raise ValueError(f"missing Boolean {key}: {text}")
    value["rationale"] = str(value.get("rationale", ""))[:1000]
    return value


def post(endpoint: str, request: dict) -> dict:
    last = None
    for attempt in range(4):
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
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="Qwen3.5-27B")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    arms = {name: args.root / name / "records" for name in ("b47_base", "b81_grounder")}
    tasks = [(arm, path) for arm, directory in arms.items() for path in sorted(directory.glob("*.json"))]
    output = args.root / "judge_qwen35_27b" / "records"
    output.mkdir(parents=True, exist_ok=True)

    def judge(task: tuple[str, Path]) -> dict:
        arm, path = task
        row = json.loads(path.read_text())
        key = hashlib.sha256(f"{arm}\0{row['id']}".encode()).hexdigest()
        destination = output / f"{key}.json"
        if destination.exists():
            return json.loads(destination.read_text())
        prompt = (
            f"Arm: {arm}\nQuestion: {row['question']}\nReference answer: {row['reference_answer']}\n"
            f"Candidate final answer:\n{row['answer']}"
        )
        request = {
            "model": args.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        started = time.perf_counter()
        payload = post(args.endpoint, request)
        raw = payload["choices"][0]["message"]["content"].strip()
        result = {
            "arm": arm, "id": row["id"], "dataset": row["dataset"], "judge": parse(raw),
            "raw_judge_output": raw, "latency_seconds": time.perf_counter() - started,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        return result

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(judge, tasks), 1):
            results.append(result)
            print(json.dumps({"done": done, "total": len(tasks), "arm": result["arm"]}), flush=True)
    by_arm: dict[str, list[dict]] = defaultdict(list)
    by_key = {}
    for row in results:
        by_arm[row["arm"]].append(row)
        by_key[(row["arm"], row["id"])] = row
    summary = {}
    for arm, rows in by_arm.items():
        summary[arm] = {"records": len(rows), **{
            field: sum(row["judge"][field] for row in rows) / len(rows)
            for field in ("correct", "factually_correct", "complete")
        }}
    ids = sorted({row["id"] for row in by_arm["b47_base"]} & {row["id"] for row in by_arm["b81_grounder"]})
    summary["paired_b81_vs_b47"] = {
        "records": len(ids),
        "strict_gains": sum(by_key[("b81_grounder", i)]["judge"]["correct"] and not by_key[("b47_base", i)]["judge"]["correct"] for i in ids),
        "strict_losses": sum(by_key[("b47_base", i)]["judge"]["correct"] and not by_key[("b81_grounder", i)]["judge"]["correct"] for i in ids),
        "strict_ties": sum(by_key[("b47_base", i)]["judge"]["correct"] == by_key[("b81_grounder", i)]["judge"]["correct"] for i in ids),
    }
    destination = args.root / "judge_qwen35_27b" / "SUMMARY.json"
    destination.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if any(summary[arm]["records"] != 100 for arm in arms) or len(ids) != 100:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
