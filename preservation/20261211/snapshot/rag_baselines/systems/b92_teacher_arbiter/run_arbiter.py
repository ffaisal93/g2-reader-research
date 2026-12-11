#!/usr/bin/env python3
"""Use a frozen teacher to arbitrate B47 versus B82 without a reference answer."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from pathlib import Path

import joblib
import requests


SYSTEM = """You are a conservative answer-selection arbiter for document visual question answering.
You receive a question, predicted question taxonomy, two candidate answers, and an UNTRUSTED evidence note produced by the planned pipeline. The evidence note can itself be incomplete or wrong.

Select the candidate most likely to answer the entire question correctly. Check every requested entity, value, comparison, explanation, calculation, and answer part. Prefer a concise answer that is fully supported. Do not assume the planned candidate is correct merely because its pipeline produced the evidence note. If the candidates are equivalent, both unsupported, or you cannot establish a material advantage, choose the stated default candidate.

Return JSON only:
{"choice":"direct" or "planned", "confidence": number from 0 to 1, "reason":"brief explanation"}
"""

HEADS = ("planning_structure", "answer_cardinality", "terminal_operation", "specialist_eligible")


def post(endpoint: str, payload: dict) -> dict:
    last = None
    for attempt in range(6):
        try:
            response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            last = error
            time.sleep(2 ** attempt)
    raise RuntimeError(last)


def parse(raw: str, default: str) -> dict:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        try:
            value = json.loads(raw[start:end + 1]) if start >= 0 and end > start else {}
        except json.JSONDecodeError:
            choice_match = re.search(r'"choice"\s*:\s*"(direct|planned)"', raw, re.I)
            confidence_match = re.search(r'"confidence"\s*:\s*([01](?:\.\d+)?)', raw, re.I)
            value = {
                "choice": choice_match.group(1).lower() if choice_match else default,
                "confidence": float(confidence_match.group(1)) if confidence_match else 0.0,
                "reason": "truncated_response",
            }
    choice = str(value.get("choice", default)).strip().lower()
    if choice not in {"direct", "planned"}:
        choice = default
    try:
        confidence = min(1.0, max(0.0, float(value.get("confidence", 0))))
    except (TypeError, ValueError):
        confidence = 0.0
    return {"choice": choice, "confidence": confidence, "reason": str(value.get("reason", ""))}


def load_models(root: Path) -> dict:
    return {head: joblib.load(root / f"{head}.joblib") for head in HEADS}


def taxonomy(question: str, models: dict) -> dict:
    result = {}
    for head, model in models.items():
        probabilities = model.predict_proba([question])[0]
        best = int(probabilities.argmax())
        result[head] = {
            "label": str(model.classes_[best]),
            "confidence": float(probabilities[best]),
        }
    return result


def load_records(roots: list[Path]) -> list[dict]:
    records = {}
    for root in roots:
        for path in root.glob("*.json"):
            row = json.loads(path.read_text())
            records[row["id"]] = row
    return [records[key] for key in sorted(records)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, action="append", required=True)
    ap.add_argument("--taxonomy-models", type=Path, required=True)
    ap.add_argument("--family", choices=("qwen3", "qwen35"), required=True)
    ap.add_argument("--split", choices=("train", "eval"), required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--shard-index", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = load_records(args.records)
    rows = [row for i, row in enumerate(rows) if i % args.num_shards == args.shard_index]
    models = load_models(args.taxonomy_models)
    args.output.mkdir(parents=True, exist_ok=True)
    default = "direct" if args.family == "qwen3" else "planned"

    def one(row: dict) -> dict:
        destination = args.output / f"{row['id']}.json"
        if destination.exists():
            return {"status": "cached", "id": row["id"]}
        tax = taxonomy(row["question"], models)
        prompt = (
            f"Model family: {args.family}\nDefault candidate: {default}\n"
            f"Question taxonomy: {json.dumps(tax, ensure_ascii=False)}\n\n"
            f"QUESTION:\n{row['question']}\n\n"
            f"DIRECT CANDIDATE:\n{row.get('direct_answer_draft', '')}\n\n"
            f"PLANNED CANDIDATE:\n{row.get('answer', '')}\n\n"
            f"UNTRUSTED PLANNED EVIDENCE NOTE:\n{row.get('evidence', '')}\n\n"
            f"PLANNED LOCATION NOTE:\n{row.get('locate', '')}"
        )
        request = {
            "model": "Qwen3.5-27B",
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        started = time.perf_counter()
        response = post(args.endpoint, request)
        choice = response["choices"][0]
        raw = choice["message"]["content"].strip()
        parsed = parse(raw, default)
        value = {
            "id": row["id"], "family": args.family, "split": args.split,
            "dataset": row["dataset"], "question": row["question"],
            "default": default, "taxonomy": tax, "arbiter": parsed,
            "raw": raw, "latency_seconds": time.perf_counter() - started,
            "usage": response.get("usage", {}), "finish_reason": choice.get("finish_reason"),
            "prompt_sha256": hashlib.sha256((SYSTEM + prompt).encode()).hexdigest(),
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        return {"status": "generated", "id": row["id"]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(one, rows), 1):
            print(json.dumps({"done": done, "total": len(rows), **result}), flush=True)


if __name__ == "__main__":
    main()
