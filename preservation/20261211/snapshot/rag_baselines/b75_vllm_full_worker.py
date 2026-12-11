#!/usr/bin/env python3
"""Run one resumable concurrent shard of the 1,100-example v2 generation."""
import hashlib
import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tokenizers import Tokenizer

import b75_vllm_smoke_worker as common

ROOT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
DATA = ROOT / "sft_1000_v2"
OUT = ROOT / "b75_qwen3vl32b_evidence_teacher_v1"
MANIFEST = DATA / "manifest.jsonl"
MODEL = Path("/lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3.5-27B")
OLD = "/mnt/maxtox-nfs-student/zff/generate_data/evidence_family_training/data/sft_1000_v2"
PROMPT_DIR = OUT / "smoke/prompts"
PASS1_PATH = PROMPT_DIR / "pass1_blind_v1.txt"
PASS2_PATH = PROMPT_DIR / "pass2_gold_guided_v1.txt"


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def remap_paths(row):
    return [p.replace(OLD, str(DATA), 1) if p.startswith(OLD) else p
            for p in row["image_paths"]]


def generate_one(item, base_url, tokenizer, prompts, prompt_hashes, records_dir):
    index, row = item
    out_path = records_dir / f"{index:04d}_{row['dataset']}.json"
    if out_path.exists():
        try:
            prior = json.loads(out_path.read_text(encoding="utf-8"))
            if (prior.get("status") == "complete"
                    and prior.get("prompt_hashes") == prompt_hashes
                    and not (prior.get("rejection_reason") or "").startswith("request_error:")):
                return index, row["family_id"], "skipped", prior.get("token_count"), prior.get("rejection_reason"), 0.0
        except Exception:
            pass

    paths = remap_paths(row)
    record = {
        "source_index": index,
        "family_id": row["family_id"],
        "dataset": row["dataset"],
        "split": row["split"],
        "question": row["question"],
        "image_paths": paths,
        "reference_answer": row["answer"],
        "blind_description": None,
        "raw_pass1": None,
        "raw_pass2": None,
        "final_evidence_description": None,
        "rejection_reason": None,
        "token_count": None,
        "length_note": None,
        "finish_reason": None,
        "pass1_finish_reason": None,
        "teacher_model": "Qwen/Qwen3.5-27B",
        "model_revision": "local checkpoint; no Hub revision metadata",
        "model_path": str(MODEL),
        "prompts": prompts,
        "prompt_hashes": prompt_hashes,
        "status": "in_progress",
    }
    start = time.time()
    try:
        if len(paths) != 5:
            record["rejection_reason"] = "expected_five_images"
        elif any(not Path(path).is_file() for path in paths):
            record["rejection_reason"] = "missing_image"
        else:
            blind, pass1_finish, pass1_usage = common.request(
                prompts["pass1"], row, paths, base_url)
            record["raw_pass1"] = blind
            record["blind_description"] = blind
            record["pass1_finish_reason"] = pass1_finish
            final, finish, pass2_usage = common.request(
                prompts["pass2"], row, paths, base_url, blind, True)
            record["raw_pass2"] = final
            record["finish_reason"] = finish
            record["pass1_usage"] = pass1_usage
            record["pass2_usage"] = pass2_usage
            label, token_count, reason, length_note = common.parse_label(final, tokenizer)
            record["final_evidence_description"] = label
            record["token_count"] = token_count
            record["rejection_reason"] = reason
            record["length_note"] = length_note
            if finish == "length":
                record["rejection_reason"] = "truncated_output"
                record["final_evidence_description"] = None
        record["status"] = "complete"
    except Exception as exc:
        record["status"] = "complete"
        record["rejection_reason"] = "request_error: " + repr(exc)
        record["error_traceback"] = traceback.format_exc()
    record["wall_seconds"] = round(time.time() - start, 3)
    common.atomic_json(out_path, record)
    state = "accepted" if record["final_evidence_description"] is not None else "rejected"
    return index, row["family_id"], state, record["token_count"], record["rejection_reason"], record["wall_seconds"]


def main():
    task_id = int(os.environ["FULL_TASK_ID"])
    task_count = int(os.environ.get("FULL_SHARDS", "4"))
    concurrency = int(os.environ.get("FULL_CONCURRENCY", "8"))
    port = int(os.environ.get("VLLM_PORT", "8000"))
    base_url = f"http://127.0.0.1:{port}/v1"
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    prompts = {
        "pass1": PASS1_PATH.read_text(encoding="utf-8").strip(),
        "pass2": PASS2_PATH.read_text(encoding="utf-8").strip(),
    }
    prompt_hashes = {key: sha(value) for key, value in prompts.items()}
    rows = [json.loads(line) for line in MANIFEST.open(encoding="utf-8")]
    mine = [(i, row) for i, row in enumerate(rows) if i % task_count == task_id]
    records_dir = OUT / "full/records"
    records_dir.mkdir(parents=True, exist_ok=True)
    print(f"full_task={task_id}/{task_count} examples={len(mine)} concurrency={concurrency}", flush=True)

    completed = accepted = rejected = skipped = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(generate_one, item, base_url, tokenizer, prompts,
                               prompt_hashes, records_dir) for item in mine]
        for future in as_completed(futures):
            index, family_id, state, tokens, reason, seconds = future.result()
            completed += 1
            accepted += state == "accepted"
            rejected += state == "rejected"
            skipped += state == "skipped"
            print(
                f"recorded index={index} family_id={family_id} state={state} "
                f"tokens={tokens} reason={reason} seconds={seconds} "
                f"progress={completed}/{len(mine)}",
                flush=True,
            )
    print(f"DONE full_task={task_id} accepted={accepted} rejected={rejected} skipped={skipped}", flush=True)


if __name__ == "__main__":
    main()
