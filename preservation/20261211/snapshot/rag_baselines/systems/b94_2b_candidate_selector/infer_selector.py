#!/usr/bin/env python3
"""Run a frozen 2B candidate selector on validation or evaluation candidates."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import time
from pathlib import Path

import joblib
import requests

from build_data import SYSTEM
from systems.b82_modular_agent.run_modular_eval import visual_content


HEADS = ("planning_structure", "answer_cardinality", "terminal_operation", "specialist_eligible")


def load_taxonomy(root: Path):
    return {head: joblib.load(root / f"{head}.joblib") for head in HEADS}


def predict_taxonomy(question: str, models: dict) -> dict:
    result = {}
    for head, model in models.items():
        probabilities = model.predict_proba([question])[0]
        result[head] = str(model.classes_[int(probabilities.argmax())])
    return result


def eval_messages(trace: dict, family: str, models: dict, visual: bool = False,
                  max_pixels: int = 250880) -> list[dict]:
    taxonomy = json.dumps(predict_taxonomy(trace["question"], models), sort_keys=True)
    user = (
        f"MODEL FAMILY: {family}\nQUESTION TAXONOMY: {taxonomy}\n\n"
        f"QUESTION:\n{trace['question']}\n\n"
        f"CANDIDATE A (direct):\n{str(trace.get('direct_answer_draft', '')).strip()}\n\n"
        f"CANDIDATE B (planned):\n{str(trace.get('answer', '')).strip()}\n\n"
        f"UNTRUSTED PLANNED EVIDENCE:\n{trace.get('evidence', '')}\n\n"
        f"PLANNED LOCATION NOTE:\n{trace.get('locate', '')}\n\n"
        "Which candidate is better? Return exactly A or B."
    )
    content = visual_content(trace["candidate_pages"], user, max_pixels) if visual else user
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def probability_b(choice: dict) -> float:
    generated = choice.get("message", {}).get("content", "").strip().upper()
    entries = choice.get("logprobs", {}).get("content", [])
    scores = {}
    if entries:
        for item in entries[0].get("top_logprobs", []):
            token = str(item.get("token", "")).strip().upper()
            if token in {"A", "B"}:
                scores[token] = float(item["logprob"])
    if "A" in scores and "B" in scores:
        a, b = scores["A"], scores["B"]
        return 1.0 / (1.0 + math.exp(max(-50.0, min(50.0, a - b))))
    return 1.0 if generated.startswith("B") else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("qwen3", "qwen35"), required=True)
    ap.add_argument("--mode", choices=("validation", "evaluation"), required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--taxonomy-models", type=Path)
    ap.add_argument("--metadata", type=Path,
                    help="JSONL containing candidate_pages, required for visual evaluation.")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--shard-index", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--visual", action="store_true")
    ap.add_argument("--max-pixels", type=int, default=250880)
    args = ap.parse_args()
    if args.mode == "validation":
        rows = [json.loads(line) for line in args.data.open() if line.strip()]
        rows = [row for row in rows if not row["swap"]]
        models = None
    else:
        rows = [json.loads(path.read_text()) for path in sorted(args.data.glob("*.json"))]
        models = load_taxonomy(args.taxonomy_models)
        if args.visual:
            if not args.metadata:
                raise RuntimeError("--metadata is required for visual evaluation")
            metadata = {row["id"]: row for row in
                        (json.loads(line) for line in args.metadata.open() if line.strip())}
            rows = [{**row, "candidate_pages": metadata[row["id"]]["candidate_pages"]} for row in rows]
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    args.output.mkdir(parents=True, exist_ok=True)

    def one(row):
        identifier = row["id"]
        destination = args.output / f"{identifier}.json"
        if destination.exists():
            return {"status": "cached", "id": identifier}
        if args.mode == "validation":
            messages = row["messages"][:-1]
            if args.visual:
                messages = [messages[0], {"role": "user", "content":
                            visual_content(row["pages"], messages[1]["content"], args.max_pixels)}]
        else:
            messages = eval_messages(row, args.family, models, args.visual, args.max_pixels)
        request = {"model": "selector", "messages": messages, "temperature": 0,
                   "max_tokens": 1, "logprobs": True, "top_logprobs": 5,
                   "chat_template_kwargs": {"enable_thinking": False}}
        last = None
        for attempt in range(5):
            try:
                response = requests.post(args.endpoint, json=request, timeout=300)
                response.raise_for_status(); payload = response.json(); break
            except requests.RequestException as error:
                last = error; time.sleep(2 ** attempt)
        else:
            raise RuntimeError(last)
        choice = payload["choices"][0]
        result = {"id": identifier, "family": args.family, "mode": args.mode,
                  "question": row.get("question") or row["messages"][1]["content"],
                  "probability_planned": probability_b(choice),
                  "generated": choice.get("message", {}).get("content", ""),
                  "usage": payload.get("usage", {})}
        if args.mode == "validation":
            result["preferred_route"] = row["preferred_route"]
            result["label_source"] = row["label_source"]
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n"); temporary.replace(destination)
        return {"status": "generated", "id": identifier}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(one, rows), 1):
            print(json.dumps({"done": index, "total": len(rows), **result}), flush=True)


if __name__ == "__main__":
    main()
