#!/usr/bin/env python3
"""Generate and independently validate balanced multimodal QA records."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

import requests

from systems.b82_modular_agent.run_modular_eval import visual_content


GENERATOR_SYSTEM = r"""
You create realistic, evidence-grounded visual document QA benchmark records.
Use only facts visibly present in the supplied page images. Do not use outside knowledge.
Create a genuinely new question; do not paraphrase the supplied old question.

The requested taxonomy is a binding contract:
- single_hop: one direct retrieval or reasoning step.
- parallel: retrieve at least two independent facts, then combine once. Neither fact locates the other.
- bridge: an intermediate entity, condition, category, year, or value determines what to retrieve next.
- compositional: at least three connected steps, or bridge reasoning followed by comparison, arithmetic,
  aggregation, or a conclusion.
- single/pair/multiple require respectively one, exactly two, or at least three independently gradable
  final answer items. Multiple may be an open list but must contain at least three supported items here.
- terminal_operation describes the last operation: retrieval, comparison_selection, arithmetic,
  counting_aggregation, verification, explanation, or mixed.
- wh_question begins with a natural WH construction; declarative_request is a natural instruction or
  declarative request; yes_no_question asks for an explicit yes/no decision. A yes/no pair question may
  also request one supporting value or reason.

The question must sound like a human benchmark author wrote it. Do not mention image IDs, supplied pages,
taxonomy labels, reasoning steps, or this generation task in the question. Avoid vague pronouns and ensure
all necessary context is in the question. Prefer substantive facts over trivial typography. Evidence text
must transcribe visible words, labels, or values closely enough for an auditor to verify it.

The task must have moderate or greater reasoning difficulty (at least 3 on a 1-5 benchmark scale). For
bridge retrieval, make a visible intermediate fact determine the final lookup rather than merely retrieving
two unrelated facts. For single-answer questions, the final answer may be one item while the route to that
item still requires the requested planning structure. Do not create difficulty through obscure wording.
For single-hop retrieval, obtain moderate difficulty from precise localization in a dense table, chart,
diagram, or technical slide while keeping the answer directly retrievable; a pair or multiple answer can
come from one visibly grouped row, series, legend, or labeled region. For parallel comparison or counting,
retrieve each requested item independently before applying the stated final operation. When the contract is
multiple plus counting_aggregation, produce at least three separately supported final counts (for example,
one count for each of three visible groups), and put those final counts in answer_items.
When the contract is multiple plus arithmetic, produce at least three separately supported final arithmetic
results, each computed from visible operands, and put those final results in answer_items. For parallel
planning, keep the operand retrievals independent rather than chaining one result into the next.

Return one JSON object only with exactly these fields:
supported, question, reference_answer, answer_items, evidence, relevant_page_ids, reasoning_steps,
planning_structure, answer_cardinality, required_answer_count, terminal_operation, question_form.
Evidence is a list of objects with page_id and visible_support. Return supported=false when the pages cannot
support the requested contract without invention.
""".strip()


VALIDATOR_SYSTEM = r"""
You are an independent quality controller for a visual document QA benchmark. Inspect the page images and
the candidate JSON. Be strict. A candidate passes only when the question is natural and unambiguous, every
answer item is visibly supported, cited page IDs are correct, the requested taxonomy matches the reasoning
actually required, and the question is materially different from the old source question.

Classify the observed planning structure, answer cardinality, terminal operation, and question form using
the supplied target definitions. Reject unsupported answers, taxonomy forcing, page references inside the
question, trivial template substitutions, malformed yes/no constructions, missing answer components, and
questions answerable from common knowledge alone.

Score difficulty for visual document QA, including the effort to localize precise cells, series, labels, or
grouped values in dense visuals and the number of requested answer items. A direct single-hop lookup can
merit difficulty 3 when precise localization in a dense table, chart, or diagram is genuinely required; do
not require multistep reasoning for that score when the target is single_hop.

Return one JSON object only:
{"pass":bool,"observed":{"planning_structure":str,"answer_cardinality":str,
"terminal_operation":str,"question_form":str},"answer_supported":bool,"evidence_correct":bool,
"all_components_present":bool,"natural_and_specific":bool,"different_from_old_question":bool,
"scores":{"grounding":1-5,"realism":1-5,"taxonomy_fit":1-5,"difficulty":1-5},"issues":[str]}
""".strip()


ALLOWED = {
    "planning_structure": {"single_hop", "parallel", "bridge", "compositional"},
    "answer_cardinality": {"single", "pair", "multiple"},
    "terminal_operation": {
        "retrieval", "comparison_selection", "arithmetic", "counting_aggregation",
        "verification", "explanation", "mixed",
    },
    "question_form": {"wh_question", "declarative_request", "yes_no_question"},
}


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


def parse_json(raw: str) -> dict:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("response is not an object")
    return value


def call_json(endpoint: str, messages: list[dict], temperature: float, seed: int,
              max_tokens: int) -> tuple[dict, dict]:
    first_raw = None
    for turn in range(2):
        request = {
            "model": "Qwen3.5-27B",
            "messages": messages,
            "temperature": temperature if turn == 0 else 0,
            "seed": seed + turn,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        started = time.perf_counter()
        payload = post(endpoint, request)
        choice = payload["choices"][0]
        raw = choice["message"]["content"].strip()
        try:
            value = parse_json(raw)
        except (json.JSONDecodeError, ValueError) as error:
            if turn == 0:
                first_raw = raw
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": (
                        f"Schema failure: {error}. Return only one valid JSON object with every required field."
                    )},
                ]
                continue
            raise
        return value, {
            "raw_output": raw,
            "first_raw_output": first_raw,
            "format_repair_used": turn == 1,
            "latency_seconds": time.perf_counter() - started,
            "usage": payload.get("usage", {}),
            "finish_reason": choice.get("finish_reason"),
            "seed": request["seed"],
        }
    raise RuntimeError("unreachable")


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def validate_generated(value: dict, target: dict, source: dict) -> list[str]:
    errors = []
    if value.get("supported") is not True:
        errors.append("generator marked unsupported")
    question = value.get("question")
    answer = value.get("reference_answer")
    if not isinstance(question, str) or not 20 <= len(question.strip()) <= 500:
        errors.append("invalid question")
    if not isinstance(answer, str) or not answer.strip():
        errors.append("invalid reference answer")
    for key in ALLOWED:
        if value.get(key) != target[key]:
            errors.append(f"{key} mismatch")
    expected_count = target["required_answer_count"]
    if value.get("required_answer_count") != expected_count:
        errors.append("required_answer_count mismatch")
    items = value.get("answer_items")
    if not isinstance(items, list) or not all(isinstance(item, str) and item.strip() for item in items):
        errors.append("invalid answer_items")
    elif target["answer_cardinality"] == "single" and len(items) != 1:
        errors.append("single does not contain one item")
    elif target["answer_cardinality"] == "pair" and len(items) != 2:
        errors.append("pair does not contain two items")
    elif target["answer_cardinality"] == "multiple" and len(items) < 3:
        errors.append("multiple contains fewer than three items")
    available = {page["id"] for page in source["candidate_pages"]}
    evidence = value.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        errors.append("missing evidence")
    else:
        for item in evidence:
            if not isinstance(item, dict) or item.get("page_id") not in available or not str(item.get("visible_support", "")).strip():
                errors.append("invalid evidence item")
                break
    relevant = value.get("relevant_page_ids")
    if not isinstance(relevant, list) or not relevant or not set(relevant) <= available:
        errors.append("invalid relevant_page_ids")
    steps = value.get("reasoning_steps")
    minimum = {"single_hop": 1, "parallel": 2, "bridge": 2, "compositional": 3}[target["planning_structure"]]
    if not isinstance(steps, list) or len(steps) < minimum:
        errors.append("too few reasoning steps")
    if isinstance(question, str):
        similarity = SequenceMatcher(None, normalize(question), normalize(source["original_question"])).ratio()
        if similarity >= 0.82:
            errors.append(f"too similar to old question: {similarity:.3f}")
        if re.search(r"\b(?:image|page)_[1-5]\b", question, re.I):
            errors.append("question mentions internal page ID")
    return errors


def validator_pass(value: dict, target: dict) -> tuple[bool, list[str]]:
    errors = []
    if value.get("pass") is not True:
        errors.append("validator rejected")
    observed = value.get("observed", {})
    for key in ALLOWED:
        if observed.get(key) != target[key]:
            errors.append(f"validator observed {key} mismatch")
    for key in (
        "answer_supported", "evidence_correct", "all_components_present",
        "natural_and_specific", "different_from_old_question",
    ):
        if value.get(key) is not True:
            errors.append(f"validator {key}=false")
    scores = value.get("scores", {})
    for key in ("grounding", "realism", "taxonomy_fit"):
        if not isinstance(scores.get(key), int) or scores[key] < 4:
            errors.append(f"validator {key} score below 4")
    if not isinstance(scores.get("difficulty"), int) or scores["difficulty"] < 3:
        errors.append("validator difficulty score below 3")
    return not errors, errors


def target_contract(target: dict, source: dict) -> str:
    return json.dumps({
        "target": {key: target[key] for key in (
            "planning_structure", "answer_cardinality", "required_answer_count",
            "terminal_operation", "question_form",
        )},
        "old_question_to_avoid": source["original_question"],
        "source_dataset": source["dataset"],
    }, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, action="append", required=True)
    parser.add_argument("--sources", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-attempts", type=int, default=6)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-pixels", type=int, default=1_003_520)
    args = parser.parse_args()

    all_targets = [json.loads(line) for path in args.targets for line in path.open() if line.strip()]
    all_targets.sort(key=lambda row: (row["split"], row["target_id"]))
    targets = [row for index, row in enumerate(all_targets) if index % args.num_shards == args.shard_index]
    if args.limit:
        targets = targets[:args.limit]
    source_pool = [json.loads(line) for path in args.sources for line in path.open() if line.strip()]
    by_split: dict[str, list[dict]] = {}
    for source in source_pool:
        by_split.setdefault(source["split"], []).append(source)
    args.output.mkdir(parents=True, exist_ok=True)
    failure_root = args.output.parent / "failures"
    failure_root.mkdir(parents=True, exist_ok=True)

    def work(target: dict) -> dict:
        destination = args.output / target["split"] / f"{target['target_id']}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            return {"status": "cached", "target_id": target["target_id"]}
        initial_source_id = target["source"]["source_id"]
        pool = by_split[target["split"]]
        base = int(hashlib.sha256(target["target_id"].encode()).hexdigest()[:12], 16)
        audits = []
        for attempt in range(args.max_attempts):
            if attempt == 0:
                source = target["source"]
            else:
                same_dataset = [item for item in pool if item["dataset"] == target["source"]["dataset"]]
                choices = same_dataset or pool
                source = choices[(base + args.seed_offset + attempt * 104729) % len(choices)]
            seed = 900_000 + args.seed_offset + base % 1_000_000 + attempt * 10
            tail = "Generate one candidate for this contract:\n" + target_contract(target, source)
            messages = [
                {"role": "system", "content": GENERATOR_SYSTEM},
                {"role": "user", "content": visual_content(source["candidate_pages"], tail, args.max_pixels)},
            ]
            try:
                generated, generation_meta = call_json(args.endpoint, messages, 0.45, seed, 950)
                generation_errors = validate_generated(generated, target, source)
            except Exception as error:  # recorded and retried; final task still fails if no candidate passes
                audits.append({"attempt": attempt, "source_id": source["source_id"], "generation_exception": str(error)})
                continue
            if generation_errors:
                audits.append({
                    "attempt": attempt, "source_id": source["source_id"],
                    "generation_errors": generation_errors, "generation": generation_meta,
                })
                continue
            candidate_text = json.dumps(generated, ensure_ascii=False)
            validator_tail = (
                "Target contract:\n" + target_contract(target, source)
                + "\nCandidate JSON:\n" + candidate_text
            )
            validator_messages = [
                {"role": "system", "content": VALIDATOR_SYSTEM},
                {"role": "user", "content": visual_content(source["candidate_pages"], validator_tail, args.max_pixels)},
            ]
            try:
                validation, validation_meta = call_json(args.endpoint, validator_messages, 0, seed + 5, 500)
                passed, validation_errors = validator_pass(validation, target)
            except Exception as error:
                audits.append({
                    "attempt": attempt, "source_id": source["source_id"],
                    "generation": generation_meta, "validation_exception": str(error),
                })
                continue
            if not passed:
                audits.append({
                    "attempt": attempt, "source_id": source["source_id"],
                    "validation_errors": validation_errors, "validation": validation,
                    "generation": generation_meta, "validation_generation": validation_meta,
                })
                continue
            record = {
                "question_id": "b90_" + hashlib.sha256(
                    (target["split"] + "\n" + generated["question"]).encode()
                ).hexdigest()[:24],
                "target_id": target["target_id"],
                "split": target["split"],
                "dataset": source["dataset"],
                "document_id": source["document_id"],
                "canonical_document_ids": source["canonical_document_ids"],
                "source_id": source["source_id"],
                "initial_source_id": initial_source_id,
                "candidate_pages": source["candidate_pages"],
                "question": generated["question"].strip(),
                "reference_answer": generated["reference_answer"].strip(),
                "answer_items": generated["answer_items"],
                "evidence": generated["evidence"],
                "relevant_page_ids": generated["relevant_page_ids"],
                "reasoning_steps": generated["reasoning_steps"],
                "planning_structure": target["planning_structure"],
                "answer_cardinality": target["answer_cardinality"],
                "required_answer_count": target["required_answer_count"],
                "terminal_operation": target["terminal_operation"],
                "question_form": target["question_form"],
                "validation": validation,
                "generation": generation_meta,
                "validation_generation": validation_meta,
                "attempt": attempt,
                "prior_attempts": audits,
                "teacher_model": "Qwen3.5-27B",
            }
            temporary = destination.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            temporary.replace(destination)
            failure = failure_root / f"{target['target_id']}.json"
            failure.unlink(missing_ok=True)
            return {"status": "generated", "target_id": target["target_id"], "attempt": attempt}
        failure = failure_root / f"{target['target_id']}.json"
        failure.write_text(json.dumps({"target": target, "attempts": audits}, ensure_ascii=False, indent=2) + "\n")
        return {"status": "failed", "target_id": target["target_id"], "attempts": len(audits)}

    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, result in enumerate(pool.map(work, targets), 1):
            failed += result["status"] == "failed"
            print(json.dumps({"done": done, "total": len(targets), **result}), flush=True)
    if failed:
        raise SystemExit(f"{failed} targets failed")


if __name__ == "__main__":
    main()
