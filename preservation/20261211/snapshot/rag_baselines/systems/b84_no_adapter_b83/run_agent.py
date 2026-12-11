#!/usr/bin/env python3
"""Run B83 with one unadapted model and prompt-only role switching."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path

from systems.b23_evidence_family_sft.run import SYSTEM as ANSWER_SYSTEM
from systems.b82_modular_agent.build_datasets import PROMPTS
from systems.b82_modular_agent.run_modular_eval import final_answer, parse_page_ids, request, visual_content
from systems.b82_modular_agent.run_recovery_eval import RECOVERY_SYSTEM
from systems.b83_guarded_router.policy import reject_b82_output, route_to_b82


def call(endpoint: str, model: str, system: str, content, max_tokens: int):
    return request(endpoint, model, system, content, max_tokens)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-pixels", type=int, default=1_003_520)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    records = args.output / "records"
    records.mkdir(parents=True, exist_ok=True)

    for done, row in enumerate(rows, 1):
        destination = records / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
        if destination.exists():
            print(json.dumps({"done": done, "total": len(rows), "status": "cached"}), flush=True)
            continue
        stages = {}
        direct_content = visual_content(
            row["candidate_pages"], "Question: " + row["question"], args.max_pixels)
        routed = route_to_b82(row["question"])
        if not routed:
            direct, stages["direct"] = call(
                args.endpoint, args.model, ANSWER_SYSTEM, direct_content, 256)
            result = {
                "id": row["id"], "dataset": row.get("dataset"), "question": row["question"],
                "reference_answer": row.get("reference_answer"), "answer": direct,
                "direct_answer_draft": direct, "selected_route": "direct",
                "route_reason": "direct_default", "candidate_rejection_reasons": [],
                "generation": stages, "model": args.model, "adapters_used": False,
                "reference_used_by_generation": False,
            }
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                direct_future = pool.submit(
                    call, args.endpoint, args.model, ANSWER_SYSTEM, direct_content, 256)
                search_future = pool.submit(
                    call, args.endpoint, args.model, PROMPTS["search"],
                    f"Original question: {row['question']}", 160)
                direct, stages["direct"] = direct_future.result()
                search, stages["search"] = search_future.result()
            locate, stages["locate"] = call(
                args.endpoint, args.model, PROMPTS["locate"],
                visual_content(
                    row["candidate_pages"],
                    f"Original question: {row['question']}\nEvidence request: {search}",
                    args.max_pixels,
                ), 192,
            )
            available = [page["id"] for page in row["candidate_pages"]]
            selected_ids = parse_page_ids(locate, available) or available
            selected = [page for page in row["candidate_pages"] if page["id"] in selected_ids]
            evidence, stages["ground"] = call(
                args.endpoint, args.model, PROMPTS["ground"],
                visual_content(selected, f"Question: {row['question']}", args.max_pixels), 320)
            solve_input = (
                f"Original question: {row['question']}\nDirect answer draft:\n{direct}\n"
                f"Evidence notes:\n{evidence}"
            )
            solve, stages["solve"] = call(
                args.endpoint, args.model, RECOVERY_SYSTEM, solve_input, 384)
            candidate = final_answer(solve)
            rejection = reject_b82_output(candidate, stages["solve"].get("finish_reason"))
            accepted = not rejection
            result = {
                "id": row["id"], "dataset": row.get("dataset"), "question": row["question"],
                "reference_answer": row.get("reference_answer"), "search": search,
                "locate": locate, "predicted_page_ids": selected_ids,
                "direct_answer_draft": direct, "evidence": evidence,
                "solve_response": solve, "answer": candidate if accepted else direct,
                "selected_route": "prompt_agent" if accepted else "direct",
                "route_reason": "prompt_agent_calculation" if accepted else "direct_invalid_candidate",
                "candidate_rejection_reasons": rejection, "generation": stages,
                "model": args.model, "adapters_used": False,
                "reference_used_by_generation": False,
            }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps({"done": done, "total": len(rows), "id": row["id"],
                          "route": result["selected_route"]}), flush=True)


if __name__ == "__main__":
    main()
