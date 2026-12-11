#!/usr/bin/env python3
"""Select B108 or B112 without rewriting either candidate answer."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import requests


SYSTEMS = {
    "strict": """You select between two answers from a document QA system. Candidate A is the established planned answer. Candidate B is an evidence-reader correction. Default to A. Select B only if the supplied document evidence identifies a specific factual contradiction in A or a specific requested answer slot that A omitted and B correctly fills. Reader agreement alone is not proof because the readers are correlated. Do not rewrite answers. Return exactly: choice: A or choice: B""",
    "coverage": """You select between two answers from a document QA system. Check every requested answer slot. Prefer candidate A unless candidate B is directly supported by precise document evidence and either corrects a factual error or supplies a missing requested item. Visual evidence is authoritative for table cells, chart values, labels and row/column bindings; text may supply explicit non-conflicting facts. Do not rewrite answers. Return exactly: choice: A or choice: B""",
    "contradiction": """Choose the safer final answer. Candidate A has strong prior reliability. Choose candidate B only when a precise quoted value, label, row/column binding, or explicit narrative fact in the evidence makes A wrong and supports B. If evidence is incomplete, ambiguous, merely agrees with B, or both answers are plausible, choose A. Do not rewrite. Return exactly: choice: A or choice: B""",
}


def load(path: Path) -> dict[str, dict]:
    values = {}
    for source in path.glob("*.json"):
        row = json.loads(source.read_text()); values[row["id"]] = row
    return values


def choose(endpoint: str, model: str, system: str, prompt: str) -> tuple[str, str, dict]:
    payload = {"model": model, "messages": [{"role": "system", "content": system},
               {"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 24,
               "chat_template_kwargs": {"enable_thinking": False}}
    last = None
    for attempt in range(5):
        try:
            started = time.perf_counter(); response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status(); value = response.json(); choice = value["choices"][0]
            raw = choice["message"]["content"].strip()
            found = re.search(r"choice\s*:\s*([AB])", raw, re.I)
            return (found.group(1).upper() if found else "A"), raw, {
                "latency_seconds": time.perf_counter() - started, "usage": value.get("usage", {}),
                "finish_reason": choice.get("finish_reason")}
        except requests.RequestException as error:
            last = error; time.sleep(2**attempt)
    raise RuntimeError(last)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b112", type=Path, required=True)
    parser.add_argument("--b108", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--variant", choices=sorted(SYSTEMS), required=True)
    parser.add_argument("--a-label", default="B108 planned")
    parser.add_argument("--b-label", default="B112 evidence fusion")
    parser.add_argument("--endpoint", required=True); parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True); parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args(); b112, b108 = load(args.b112), load(args.b108)
    selected = set(b112) & set(b108)
    if args.manifest: selected &= {row["id"] for row in json.loads(args.manifest.read_text())}
    ids = [qid for index, qid in enumerate(sorted(selected)) if index % args.num_shards == args.shard_index]
    args.output.mkdir(parents=True, exist_ok=True)
    for done, qid in enumerate(ids, 1):
        source, planned = b112[qid], b108[qid]
        destination = args.output / (hashlib.sha256(qid.encode()).hexdigest() + ".json")
        if destination.exists(): continue
        prompt = (f"Question:\n{source['question']}\n\nCandidate A ({args.a_label}):\n{planned['answer']}\n\n"
                  f"Candidate B ({args.b_label}):\n{source['answer']}\n\n"
                  f"Visual reader evidence:\n{source['visual_response']}\n\nText reader evidence:\n{source['textual_response']}")
        decision, raw, generation = choose(args.endpoint, args.model, SYSTEMS[args.variant], prompt)
        selected_row = planned if decision == "A" else source
        value = {**source, "answer": selected_row["answer"], "selected_candidate": decision,
                 "selector_response": raw, "selector_variant": args.variant,
                 "generation": {**source.get("generation", {}), "b114_selector": generation},
                 "framework": f"B114 {args.variant}: conservative B108/B112 candidate selector"}
        temporary = destination.with_suffix(".tmp"); temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n"); temporary.replace(destination)
        print(json.dumps({"done": done, "total": len(ids), "id": qid, "choice": decision}), flush=True)


if __name__ == "__main__": main()
