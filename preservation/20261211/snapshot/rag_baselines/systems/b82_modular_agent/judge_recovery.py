#!/usr/bin/env python3
"""Semantic judge for B82 recovery arms, paired with the already judged B47 outputs."""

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


ANSWER_SYSTEM = (
    "You are a strict final-answer judge. Compare a candidate answer with the question and reference "
    "answer. Return one JSON object only with Boolean fields correct, factually_correct, and complete, "
    "plus a rationale of at most 16 words. correct means semantically correct and complete; "
    "factually_correct means no material false claim; complete means every requested part is answered."
)
EVIDENCE_SYSTEM = (
    "You are a strict evidence-grounding judge. Compare a candidate evidence report with a verified "
    "evidence report and reference answer. A derived answer need not be calculated. Return one JSON "
    "object only with Boolean fields correct, factually_correct, complete, and reference_specific, "
    "plus a rationale of at most 16 words. correct is true only when source facts are compatible with "
    "and sufficient for the reference answer and the reference identifies a visible source."
)
ARMS = ("direct_holistic_selected", "direct_holistic_all", "direct_atomic", "holistic_selected")


def parse(text: str, fields: tuple[str, ...]) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        value = json.loads(match.group(0)) if match else {}
    for field in fields:
        if not isinstance(value.get(field), bool):
            raise ValueError(f"missing Boolean {field}: {text}")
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
    parser.add_argument("--recovery-records", type=Path, required=True)
    parser.add_argument("--evaluation-data", type=Path, required=True)
    parser.add_argument("--b47-judge-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="Qwen3.5-27B")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    recovery = {}
    for path in args.recovery_records.glob("*.json"):
        row = json.loads(path.read_text()); recovery[row["id"]] = row
    truth = {row["id"]: row for row in (json.loads(x) for x in args.evaluation_data.read_text().splitlines() if x)}
    b47_judges = {}
    for path in args.b47_judge_records.glob("*.json"):
        row = json.loads(path.read_text())
        if row.get("kind") == "answer" and row.get("arm") == "b47_base":
            b47_judges[row["id"]] = row
    ids = sorted(set(recovery) & set(truth) & set(b47_judges))
    if len(ids) != 100:
        raise SystemExit(f"expected 100 aligned IDs, got {len(ids)}")
    tasks = [("answer", arm, item_id) for item_id in ids for arm in ARMS]
    tasks += [("evidence", arm, item_id) for item_id in ids for arm in ("holistic_selected", "holistic_all")]
    records_dir = args.output / "records"; records_dir.mkdir(parents=True, exist_ok=True)

    def judge(task):
        kind, arm, item_id = task
        destination = records_dir / (hashlib.sha256(f"{kind}\0{arm}\0{item_id}".encode()).hexdigest() + ".json")
        if destination.exists():
            return json.loads(destination.read_text())
        row, gold = recovery[item_id], truth[item_id]
        if kind == "answer":
            candidate = row["answers"][arm]["answer"]
            fields = ("correct", "factually_correct", "complete"); system = ANSWER_SYSTEM
            prompt = f"Arm: {arm}\nQuestion: {gold['question']}\nReference answer: {gold['reference_answer']}\nCandidate final answer:\n{candidate}"
        else:
            candidate = row[arm]
            fields = ("correct", "factually_correct", "complete", "reference_specific"); system = EVIDENCE_SYSTEM
            prompt = (f"Arm: {arm}\nQuestion: {gold['question']}\nReference answer: {gold['reference_answer']}\n"
                      f"Verified evidence report:\n{gold['audited_evidence']}\nCandidate evidence report:\n{candidate}")
        payload = {"model": args.model, "messages": [{"role": "system", "content": system},
                   {"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 128,
                   "chat_template_kwargs": {"enable_thinking": False}, "response_format": {"type": "json_object"}}
        started = time.perf_counter()
        raw = post(args.endpoint, payload)["choices"][0]["message"]["content"].strip()
        result = {"kind": kind, "arm": arm, "id": item_id, "dataset": gold["dataset"],
                  "judge": parse(raw, fields), "raw_judge_output": raw,
                  "latency_seconds": time.perf_counter() - started}
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n"); temporary.replace(destination)
        return result

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(judge, tasks), 1):
            results.append(result)
            print(json.dumps({"done": done, "total": len(tasks), "kind": result["kind"], "arm": result["arm"]}), flush=True)
    grouped = defaultdict(list); indexed = {}
    for row in results:
        grouped[(row["kind"], row["arm"])].append(row); indexed[(row["kind"], row["arm"], row["id"])] = row
    summary = {"status": "PASS", "aligned_records": len(ids), "judge_model": args.model,
               "answer_b47_base": {"records": 100, **{f: sum(b47_judges[i]["judge"][f] for i in ids) / 100
                                                         for f in ("correct", "factually_correct", "complete")}}}
    for (kind, arm), rows in sorted(grouped.items()):
        fields = ("correct", "factually_correct", "complete") + (("reference_specific",) if kind == "evidence" else ())
        summary[f"{kind}_{arm}"] = {"records": len(rows), **{f: sum(r["judge"][f] for r in rows) / len(rows) for f in fields}}
        if kind == "answer":
            summary[f"paired_{arm}_vs_b47"] = {
                "records": 100,
                "strict_gains": sum(indexed[(kind, arm, i)]["judge"]["correct"] and not b47_judges[i]["judge"]["correct"] for i in ids),
                "strict_losses": sum(b47_judges[i]["judge"]["correct"] and not indexed[(kind, arm, i)]["judge"]["correct"] for i in ids),
                "strict_ties": sum(b47_judges[i]["judge"]["correct"] == indexed[(kind, arm, i)]["judge"]["correct"] for i in ids),
            }
    (args.output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
