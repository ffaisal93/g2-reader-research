#!/usr/bin/env python3
"""Judge B82 final answers against B47 and judge B82's composed evidence."""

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
    "You are a strict evidence-grounding judge. Compare candidate evidence notes with a verified "
    "evidence report and reference answer. A derived answer need not be calculated. Return one JSON "
    "object only with Boolean fields correct, factually_correct, complete, and reference_specific, "
    "plus a rationale of at most 16 words. correct is true only when the source facts are compatible "
    "with and sufficient for the reference answer and references identify visible sources. Ignore "
    "irrelevant notes only when they contain no material false or conflicting claims."
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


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
    parser.add_argument("--b82-records", type=Path, required=True)
    parser.add_argument("--b47-records", type=Path, required=True)
    parser.add_argument("--evaluation-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="Qwen3.5-27B")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    b82 = {row["id"]: row for row in map(read_json, sorted(args.b82_records.glob("*.json")))}
    b47 = {row["id"]: row for row in map(read_json, sorted(args.b47_records.glob("*.json")))}
    verified = {row["id"]: row for row in read_jsonl(args.evaluation_data)}
    ids = sorted(set(b82) & set(b47) & set(verified))
    if len(ids) != 100:
        raise SystemExit(f"expected 100 aligned examples, got {len(ids)}")

    tasks = []
    for item_id in ids:
        tasks.extend((("answer", "b47_base", item_id), ("answer", "b82_modular", item_id),
                      ("evidence", "b82_modular", item_id)))
    records_dir = args.output / "records"
    records_dir.mkdir(parents=True, exist_ok=True)

    def judge(task: tuple[str, str, str]) -> dict:
        kind, arm, item_id = task
        key = hashlib.sha256(f"{kind}\0{arm}\0{item_id}".encode()).hexdigest()
        destination = records_dir / f"{key}.json"
        if destination.exists():
            return read_json(destination)
        truth = verified[item_id]
        if kind == "answer":
            candidate = b47[item_id]["answer"] if arm == "b47_base" else b82[item_id]["answer"]
            system = ANSWER_SYSTEM
            fields = ("correct", "factually_correct", "complete")
            prompt = (
                f"Arm: {arm}\nQuestion: {truth['question']}\nReference answer: {truth['reference_answer']}\n"
                f"Candidate final answer:\n{candidate}"
            )
        else:
            candidate = "\n\n".join(b82[item_id].get("evidence_notes", []))
            system = EVIDENCE_SYSTEM
            fields = ("correct", "factually_correct", "complete", "reference_specific")
            prompt = (
                f"Arm: {arm}\nQuestion: {truth['question']}\nReference answer: {truth['reference_answer']}\n"
                f"Verified evidence report:\n{truth['audited_evidence']}\nCandidate evidence notes:\n{candidate}"
            )
        request = {
            "model": args.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        started = time.perf_counter()
        raw = post(args.endpoint, request)["choices"][0]["message"]["content"].strip()
        result = {
            "kind": kind, "arm": arm, "id": item_id, "dataset": truth["dataset"],
            "judge": parse(raw, fields), "raw_judge_output": raw,
            "latency_seconds": time.perf_counter() - started,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        return result

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(judge, tasks), 1):
            results.append(result)
            print(json.dumps({"done": done, "total": len(tasks), "kind": result["kind"],
                              "arm": result["arm"]}), flush=True)

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    indexed = {}
    for row in results:
        grouped[(row["kind"], row["arm"])].append(row)
        indexed[(row["kind"], row["arm"], row["id"])] = row
    summary: dict = {"status": "PASS", "aligned_records": len(ids), "judge_model": args.model}
    for (kind, arm), rows in sorted(grouped.items()):
        fields = ("correct", "factually_correct", "complete") + (("reference_specific",) if kind == "evidence" else ())
        summary[f"{kind}_{arm}"] = {
            "records": len(rows),
            **{field: sum(row["judge"][field] for row in rows) / len(rows) for field in fields},
        }
    summary["paired_b82_vs_b47"] = {
        "records": len(ids),
        "strict_gains": sum(indexed[("answer", "b82_modular", i)]["judge"]["correct"] and
                            not indexed[("answer", "b47_base", i)]["judge"]["correct"] for i in ids),
        "strict_losses": sum(indexed[("answer", "b47_base", i)]["judge"]["correct"] and
                             not indexed[("answer", "b82_modular", i)]["judge"]["correct"] for i in ids),
        "strict_ties": sum(indexed[("answer", "b47_base", i)]["judge"]["correct"] ==
                           indexed[("answer", "b82_modular", i)]["judge"]["correct"] for i in ids),
    }
    (args.output / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
