#!/usr/bin/env python3
"""Independently judge frozen B47 and B82 answers for router supervision."""

from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, time
from pathlib import Path
import requests
from experiments.b83_qwen35_2b_live_router.scripts.judge import SYSTEM, parse_object
from systems.b83_guarded_router.policy import reject_b82_output

def post(endpoint: str, payload: dict) -> dict:
    last = None
    for attempt in range(5):
        try:
            response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status(); return response.json()
        except requests.RequestException as error:
            last = error; time.sleep(2 ** attempt)
    raise RuntimeError(last)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True); ap.add_argument("--family", required=True)
    ap.add_argument("--endpoint", required=True); ap.add_argument("--shard-index", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True); ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.data.open() if x.strip()]
    rows = [x for i, x in enumerate(rows) if i % args.num_shards == args.shard_index]
    predictions = {}
    for path in args.predictions.glob("*.json"):
        value = json.loads(path.read_text()); predictions[value["id"]] = value
    args.output.mkdir(parents=True, exist_ok=True)

    def one(candidate: str, arm: str, row: dict) -> dict:
        prompt = (f"Candidate type: final_answer\nArm: {arm}\nQuestion: {row['question']}\n"
                  f"Reference answer: {row['reference_answer']}\nCandidate:\n{candidate}")
        request = {"model": "Qwen3.5-27B", "messages": [{"role": "system", "content": SYSTEM},
                   {"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 128,
                   "chat_template_kwargs": {"enable_thinking": False}, "response_format": {"type": "json_object"}}
        started = time.perf_counter(); response = post(args.endpoint, request); choice = response["choices"][0]
        raw = choice["message"]["content"].strip()
        return {"judge": parse_object(raw), "raw": raw, "latency_seconds": time.perf_counter() - started,
                "usage": response.get("usage", {}), "finish_reason": choice.get("finish_reason"),
                "prompt_sha256": hashlib.sha256((SYSTEM + prompt).encode()).hexdigest()}

    def judge(row: dict) -> dict:
        destination = args.output / f"{row['id']}.json"
        if destination.exists(): return {"status": "cached", "id": row["id"]}
        pred = predictions[row["id"]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            b47f = pool.submit(one, pred["direct_answer_draft"], f"{args.family}_b47", row)
            b82f = pool.submit(one, pred["answer"], f"{args.family}_b82", row)
            b47, b82 = b47f.result(), b82f.result()
        finish_reason = pred.get("generation", {}).get("solve", {}).get("finish_reason")
        rejection_reasons = reject_b82_output(pred["answer"], finish_reason)
        value = {"id": row["id"], "family": args.family, "dataset": row["dataset"],
                 "question": row["question"], "reference_answer": row["reference_answer"],
                 "b47_answer": pred["direct_answer_draft"], "b82_answer": pred["answer"],
                 "b47": b47, "b82": b82,
                 "b82_output_valid": not rejection_reasons,
                 "b82_output_rejection_reasons": rejection_reasons}
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n"); temporary.replace(destination)
        return {"status": "generated", "id": row["id"]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(judge, rows), 1):
            print(json.dumps({"done": done, "total": len(rows), **result}), flush=True)

if __name__ == "__main__": main()
