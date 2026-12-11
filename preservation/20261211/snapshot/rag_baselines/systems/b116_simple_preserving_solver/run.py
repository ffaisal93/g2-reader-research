#!/usr/bin/env python3
"""Rerun only the prompt-B82 final solver using cached direct/evidence traces."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import requests


SYSTEM = """You are the final answer editor for document question answering.

You receive the original question, a direct visual answer draft, and a grounded evidence note.
Use the direct draft as the default. Correct it only when the evidence explicitly identifies the
contradicting entity, value, row, column, or statement. Do not replace a complete draft with a
shorter answer. Answer every requested part and retain necessary entities, values, units,
comparisons, and explanations. For how/why questions, return a complete explanatory sentence.
If the evidence is incomplete, ambiguous, or conflicts without an explicit binding, preserve the
direct draft. Do not show analysis and do not use square brackets.

Return exactly one line beginning with:
final_answer: <complete answer>"""

GATE_SYSTEM = """You are a conservative correction gate for document question answering.

The direct visual answer draft is the default. Do not rewrite, shorten, summarize, or polish it.
Return KEEP unless the grounded evidence explicitly proves that the draft is wrong or incomplete
for the same entity, row, column, field, or requested answer slot. A replacement is allowed only
when the evidence supplies a complete answer to every requested part. Ambiguous, partial,
indirect, or conflicting evidence means KEEP. Never replace a complete answer with only a count,
index, option number, or isolated value.

Return exactly one of these forms:
KEEP
REPLACE: <complete answer to every requested part>"""


def load(paths: List[Path]) -> Dict[str, dict]:
    values = {}
    for path in paths:
        for source in path.glob("*.json"):
            row = json.loads(source.read_text()); values[row.get("id", row.get("question_id"))] = row
    return values


def request(endpoint: str, model: str, prompt: str, system: str) -> Tuple[str, dict]:
    payload = {"model": model, "messages": [{"role": "system", "content": system},
        {"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 192,
        "chat_template_kwargs": {"enable_thinking": False}}
    last = None
    for attempt in range(5):
        try:
            started = time.perf_counter(); response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status(); value = response.json(); choice = value["choices"][0]
            return choice["message"]["content"].strip(), {"latency_seconds": time.perf_counter()-started,
                "usage": value.get("usage", {}), "finish_reason": choice.get("finish_reason")}
        except requests.RequestException as error:
            last = error; time.sleep(2**attempt)
    raise RuntimeError(last)


def final_answer(text: str) -> str:
    found = re.search(r"final_answer\s*:\s*(.*)", text, re.I | re.S)
    value = found.group(1).strip() if found else text.strip()
    if value.startswith("[") and value.endswith("]"): value = value[1:-1].strip()
    return value


def gated_answer(text: str, direct: str) -> str:
    found = re.match(r"\s*REPLACE\s*:\s*(.+)", text, re.I | re.S)
    if not found:
        return direct.strip()
    value = found.group(1).strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1].strip()
    return value or direct.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--endpoint", required=True); parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strategy", choices=("editor", "gate"), default="editor")
    parser.add_argument("--shard-index", type=int, required=True); parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args(); traces = load(args.traces); selected = set(traces)
    if args.manifest: selected &= {row["id"] for row in json.loads(args.manifest.read_text())}
    ids = [qid for index, qid in enumerate(sorted(selected)) if index % args.num_shards == args.shard_index]
    args.output.mkdir(parents=True, exist_ok=True)
    for done, qid in enumerate(ids, 1):
        row = traces[qid]; destination = args.output / (hashlib.sha256(qid.encode()).hexdigest()+".json")
        if destination.exists(): continue
        prompt = (f"Original question:\n{row['question']}\n\nDirect visual answer draft:\n"
                  f"{row['direct_answer_draft']}\n\nGrounded evidence note:\n{row['evidence']}")
        system = GATE_SYSTEM if args.strategy == "gate" else SYSTEM
        raw, generation = request(args.endpoint, args.model, prompt, system)
        answer = gated_answer(raw, row["direct_answer_draft"]) if args.strategy == "gate" else final_answer(raw)
        value = {**row, "answer": answer, "solve_response": raw,
                 "original_prompt_b82_answer": row["answer"], "generation": {**row.get("generation", {}),
                 "simple_preserving_solve": generation}, "framework": "B116 cached prompt-B82 trace + simple preserving solver",
                 "solver_strategy": args.strategy}
        temporary = destination.with_suffix(".tmp"); temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n"); temporary.replace(destination)
        print(json.dumps({"done":done,"total":len(ids),"id":qid}),flush=True)


if __name__ == "__main__": main()
