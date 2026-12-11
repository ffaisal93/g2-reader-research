#!/usr/bin/env python3
"""Run one resumable shard of the 25-example vLLM visual smoke test."""
import base64
import hashlib
import json
import mimetypes
import os
import re
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
OUT = ROOT / "b75_qwen3vl32b_evidence_teacher_v1"
MANIFEST = ROOT / "sft_1000/manifest.jsonl"
MODEL = Path("/lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3.5-27B")
TOKENIZER_JSON = MODEL / "tokenizer.json"
OLD = "/mnt/maxtox-nfs-student/zff/generate_data/evidence_family_training/data/sft_1000"
NEW = str(ROOT / "sft_1000")
PROMPT_DIR = OUT / "smoke/prompts"
PASS1_PATH = PROMPT_DIR / "pass1_blind_v1.txt"
PASS2_PATH = PROMPT_DIR / "pass2_gold_guided_v1.txt"
TOKEN_TARGET_MIN, TOKEN_TARGET_MAX = 250, 350


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def selected_rows():
    rows = [json.loads(line) for line in MANIFEST.open()]
    by_dataset = {}
    for row in rows:
        by_dataset.setdefault(row["dataset"], []).append(row)
    selected = []
    for dataset in sorted(by_dataset):
        subset = by_dataset[dataset]
        for i in range(5):
            selected.append(subset[round(i * (len(subset) - 1) / 4)])
    return selected


def image_paths(row):
    return [p.replace(OLD, NEW, 1) if p.startswith(OLD) else p for p in row["image_paths"]]


def request(prompt, row, paths, base_url, blind=None, with_reference=False):
    content = [{"type": "text", "text": "Question: " + row["question"]}]
    for path in paths:
        image = Path(path)
        mime = mimetypes.guess_type(image.name)[0] or "image/jpeg"
        encoded = base64.b64encode(image.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
    if blind:
        content.append({"type": "text", "text": "Pass 1 description: " + blind})
    if with_reference:
        content.append({
            "type": "text",
            "text": "Reference answer for consistency verification only; it is not visual evidence: " + row["answer"],
        })
    content.append({"type": "text", "text": prompt})
    body = {
        "model": "Qwen3.5-27B",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 550,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urlopen(req, timeout=900) as response:
        result = json.load(response)
    choice = result["choices"][0]
    return choice["message"].get("content", ""), choice.get("finish_reason"), result.get("usage", {})


def parse_label(raw, tokenizer):
    lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    if not lines or not lines[0].startswith("evidence:"):
        return None, None, "format_violation", None
    reference_positions = [i for i, line in enumerate(lines) if line.startswith("reference:")]
    if len(reference_positions) != 1 or reference_positions[0] == 0:
        return None, None, "format_violation", None
    reference_index = reference_positions[0]
    if reference_index != len(lines) - 1:
        return None, None, "format_violation", None
    evidence_parts = [lines[0][len("evidence:"):].strip(), *lines[1:reference_index]]
    evidence = " ".join(part for part in evidence_parts if part).strip()
    reference = lines[reference_index][len("reference:"):].strip()
    if not evidence or not reference:
        return None, None, "empty_evidence_or_reference", None
    if evidence.strip().lower().startswith("reject"):
        return None, 0, "teacher_reject", None
    n_tokens = len(tokenizer.encode(evidence).ids)
    if n_tokens < TOKEN_TARGET_MIN:
        length_note = "below_preferred_length"
    elif n_tokens > TOKEN_TARGET_MAX:
        length_note = "above_preferred_length"
    else:
        length_note = None
    normalized = f"evidence: {evidence}\nreference: {reference}"
    return normalized, n_tokens, None, length_note


def atomic_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def main():
    from tokenizers import Tokenizer

    task_id = int(os.environ.get("SMOKE_TASK_ID", os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    task_count = int(os.environ.get("SMOKE_SHARDS", "4"))
    port = int(os.environ.get("VLLM_PORT", "8000"))
    base_url = f"http://127.0.0.1:{port}/v1"
    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))
    prompt1 = PASS1_PATH.read_text(encoding="utf-8").strip()
    prompt2 = PASS2_PATH.read_text(encoding="utf-8").strip()
    prompts = {"pass1": prompt1, "pass2": prompt2}
    prompt_hashes = {key: sha(value) for key, value in prompts.items()}
    chosen = selected_rows()
    mine = [(i, row) for i, row in enumerate(chosen) if i % task_count == task_id]
    records_dir = OUT / "smoke/records"
    records_dir.mkdir(parents=True, exist_ok=True)
    print(f"array_task={task_id}/{task_count} examples={[i for i, _ in mine]} port={port}", flush=True)

    for global_index, row in mine:
        out_path = records_dir / f"{global_index:02d}_{row['dataset']}.json"
        if out_path.exists():
            try:
                prior = json.loads(out_path.read_text())
                prior_reason = prior.get("rejection_reason") or ""
                same_prompts = prior.get("prompt_hashes") == prompt_hashes
                if (prior.get("status") == "complete" and same_prompts
                        and not prior_reason.startswith("request_error:")):
                    print(f"skip existing index={global_index} family_id={row['family_id']}", flush=True)
                    continue
            except Exception:
                pass

        paths = image_paths(row)
        record = {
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
                blind, pass1_finish, pass1_usage = request(prompt1, row, paths, base_url)
                record["raw_pass1"] = blind
                record["blind_description"] = blind
                record["pass1_finish_reason"] = pass1_finish
                final, finish, usage = request(prompt2, row, paths, base_url, blind, True)
                record["raw_pass2"] = final
                record["finish_reason"] = finish
                record["pass1_usage"] = pass1_usage
                record["pass2_usage"] = usage
                label, token_count, reason, length_note = parse_label(final, tokenizer)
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
            record["error_traceback"] = __import__("traceback").format_exc()
        record["wall_seconds"] = round(time.time() - start, 3)
        atomic_json(out_path, record)
        print(
            f"saved index={global_index} family_id={row['family_id']} "
            f"accepted={record['final_evidence_description'] is not None} "
            f"tokens={record['token_count']} reason={record['rejection_reason']} "
            f"seconds={record['wall_seconds']}",
            flush=True,
        )

    print(f"DONE shard={task_id} processed={len(mine)}", flush=True)


if __name__ == "__main__":
    main()
