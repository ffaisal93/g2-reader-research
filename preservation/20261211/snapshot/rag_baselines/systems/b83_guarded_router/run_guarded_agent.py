#!/usr/bin/env python3
"""Run B83: B47 by default, guarded B82 for explicit calculation/comparison."""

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


def direct_answer(endpoint: str, row: dict, max_pixels: int) -> tuple[str, dict]:
    return request(
        endpoint, "b47", ANSWER_SYSTEM,
        visual_content(row["candidate_pages"], "Question: " + row["question"], max_pixels), 256,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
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
        routed = route_to_b82(row["question"])
        if not routed:
            direct, stages["direct"] = direct_answer(args.endpoint, row, args.max_pixels)
            result = {
                "id": row["id"], "dataset": row.get("dataset"), "question": row["question"],
                "reference_answer": row.get("reference_answer"), "answer": direct,
                "direct_answer_draft": direct, "selected_arm": "b47",
                "route_reason": "b47_default", "b82_rejection_reasons": [],
                "generation": stages, "reference_used_by_generation": False,
            }
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                direct_future = pool.submit(direct_answer, args.endpoint, row, args.max_pixels)
                search_future = pool.submit(
                    request, args.endpoint, "search", PROMPTS["search"],
                    f"Original question: {row['question']}", 160,
                )
                direct, stages["direct"] = direct_future.result()
                search, stages["search"] = search_future.result()
            locate, stages["locate"] = request(
                args.endpoint, "locate", PROMPTS["locate"],
                visual_content(
                    row["candidate_pages"],
                    f"Original question: {row['question']}\nEvidence request: {search}",
                    args.max_pixels,
                ), 192,
            )
            available = [page["id"] for page in row["candidate_pages"]]
            selected_ids = parse_page_ids(locate, available) or available
            selected = [page for page in row["candidate_pages"] if page["id"] in selected_ids]
            evidence, stages["ground"] = request(
                args.endpoint, "ground", PROMPTS["ground"],
                visual_content(selected, f"Question: {row['question']}", args.max_pixels), 320,
            )
            solve_input = (
                f"Original question: {row['question']}\nDirect answer draft:\n{direct}\n"
                f"Evidence notes:\n{evidence}"
            )
            solve, stages["solve"] = request(args.endpoint, "solve", RECOVERY_SYSTEM, solve_input, 384)
            candidate = final_answer(solve)
            rejection = reject_b82_output(candidate, stages["solve"].get("finish_reason"))
            use_b82 = not rejection
            result = {
                "id": row["id"], "dataset": row.get("dataset"), "question": row["question"],
                "reference_answer": row.get("reference_answer"), "search": search,
                "locate": locate, "predicted_page_ids": selected_ids,
                "direct_answer_draft": direct, "evidence": evidence,
                "solve_response": solve, "answer": candidate if use_b82 else direct,
                "selected_arm": "b82" if use_b82 else "b47",
                "route_reason": "b82_calculation" if use_b82 else "b47_invalid_b82",
                "b82_rejection_reasons": rejection, "generation": stages,
                "reference_used_by_generation": False,
            }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)
        print(json.dumps({
            "done": done, "total": len(rows), "id": row["id"],
            "selected_arm": result["selected_arm"], "route_reason": result["route_reason"],
        }), flush=True)


if __name__ == "__main__":
    main()
