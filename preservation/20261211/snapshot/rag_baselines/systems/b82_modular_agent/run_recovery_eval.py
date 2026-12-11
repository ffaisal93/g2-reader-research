#!/usr/bin/env python3
"""Evaluate recovery paths that preserve B47's direct answer while using modular evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from systems.b82_modular_agent.build_datasets import PROMPTS
from systems.b82_modular_agent.run_modular_eval import final_answer, request, visual_content


RECOVERY_SYSTEM = (
    PROMPTS["solve"]
    + " A direct answer draft is also supplied. Preserve it when the evidence supports it; correct it only "
      "when a supplied evidence note clearly supports the correction. Do not add unsupported details."
)


def load_records(directory: Path) -> dict[str, dict]:
    rows = {}
    for path in directory.glob("*.json"):
        row = json.loads(path.read_text())
        rows[row["id"]] = row
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--modular-records", type=Path, required=True)
    parser.add_argument("--b47-records", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-pixels", type=int, default=1_003_520)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    modular = load_records(args.modular_records)
    b47 = load_records(args.b47_records)
    records = args.output / "records"
    records.mkdir(parents=True, exist_ok=True)

    for done, row in enumerate(rows, 1):
        destination = records / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
        if destination.exists():
            print(json.dumps({"done": done, "total": len(rows), "status": "cached"}), flush=True)
            continue
        prior = modular[row["id"]]
        direct = b47[row["id"]]["answer"]
        selected = [p for p in row["candidate_pages"] if p["id"] in prior["predicted_page_ids"]]
        if not selected:
            selected = row["candidate_pages"]
        holistic_selected, selected_meta = request(
            args.endpoint, "ground", PROMPTS["ground"],
            visual_content(selected, f"Question: {row['question']}", args.max_pixels), 320)
        holistic_all, all_meta = request(
            args.endpoint, "ground", PROMPTS["ground"],
            visual_content(row["candidate_pages"], f"Question: {row['question']}", args.max_pixels), 320)

        evidence_sets = {
            "holistic_selected": [holistic_selected],
            "holistic_all": [holistic_all],
            "direct_atomic": prior["evidence_notes"],
            "direct_holistic_selected": [holistic_selected],
            "direct_holistic_all": [holistic_all],
            "direct_all_evidence": [holistic_selected, holistic_all, *prior["evidence_notes"]],
        }
        answers = {}
        solve_generation = {}
        for arm, notes in evidence_sets.items():
            has_direct = arm.startswith("direct_")
            solve_input = f"Original question: {row['question']}\n"
            if has_direct:
                solve_input += f"Direct answer draft:\n{direct}\n"
            solve_input += "Evidence notes:\n" + "\n\n".join(notes)
            solve, metadata = request(args.endpoint, "solve", RECOVERY_SYSTEM if has_direct else PROMPTS["solve"], solve_input, 384)
            answers[arm] = {"response": solve, "answer": final_answer(solve)}
            solve_generation[arm] = metadata
        result = {
            "id": row["id"], "dataset": row["dataset"], "question": row["question"],
            "reference_answer": row["reference_answer"], "direct_b47": direct,
            "relevant_page_ids": row["relevant_page_ids"], "predicted_page_ids": prior["predicted_page_ids"],
            "holistic_selected": holistic_selected, "holistic_all": holistic_all,
            "atomic_evidence": prior["evidence_notes"], "answers": answers,
            "generation": {"ground_selected": selected_meta, "ground_all": all_meta, "solve": solve_generation},
            "reference_used_by_generation": False,
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps({"done": done, "total": len(rows), "id": row["id"]}), flush=True)


if __name__ == "__main__":
    main()
