#!/usr/bin/env python3
"""Generate two-pass text evidence labels from B78 top-7 retrieval records."""

import hashlib
import json
import os
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
RETRIEVAL = ROOT / "b78_b5_text_records_v1" / "text_manifest.jsonl"
OUT = ROOT / "b78_text_evidence_teacher_v1"
MODEL = Path("/lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3.5-27B")
PROMPTS = OUT / "prompts"


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_rows(mode):
    rows = [json.loads(line) for line in RETRIEVAL.open(encoding="utf-8") if line.strip()]
    if mode == "full":
        return rows
    by_dataset = {}
    for row in rows:
        by_dataset.setdefault(row["dataset"], []).append(row)
    # Deterministic 25-record smoke set, balanced over the three PDF datasets.
    targets = {"qasper": 9, "scigraphqa": 8, "spiqa": 8}
    selected = []
    for dataset in sorted(by_dataset):
        subset = by_dataset[dataset]
        count = targets[dataset]
        indices = [round(i * (len(subset) - 1) / (count - 1)) for i in range(count)]
        selected.extend(subset[index] for index in indices)
    return selected


def format_chunks(row):
    blocks = []
    for rank, hit in enumerate(row["text_hits"], 1):
        blocks.append(
            f"===== Retrieved rank {rank} =====\n"
            f"Source metadata (do not expose as the final reference): "
            f"document={hit['document']}; chunk={hit['chunk_id']}\n"
            f"{hit['text']}"
        )
    return "\n\n".join(blocks)


def request_model(base_url, messages, max_tokens=800):
    body = {
        "model": "Qwen3.5-27B",
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urlopen(request, timeout=1200) as response:
        result = json.load(response)
    choice = result["choices"][0]
    return choice["message"].get("content", ""), choice.get("finish_reason"), result.get("usage", {})


def parse_label(raw, finish_reason):
    if finish_reason == "length":
        return None, "truncated_output"
    lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    if len(lines) != 2 or not lines[0].startswith("evidence:") or not lines[1].startswith("reference:"):
        return None, "format_violation"
    evidence = lines[0][len("evidence:"):].strip()
    reference = lines[1][len("reference:"):].strip()
    if not evidence or not reference:
        return None, "empty_evidence_or_reference"
    if evidence.upper().startswith("REJECT"):
        return None, "insufficient_retrieved_evidence"
    opaque = re.compile(r"(?:qasper|scigraphqa|spiqa)::|chunk-\d+", re.I)
    if opaque.search(reference):
        return None, "opaque_reference"
    return f"evidence: {evidence}\nreference: {reference}", None


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def process(index, row, records_dir, base_url, prompts, prompt_hashes):
    path = records_dir / f"{index:04d}_{row['dataset']}.json"
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing.get("status") == "complete" and existing.get("prompt_hashes") == prompt_hashes:
                return "skip", index, existing.get("rejection_reason")
        except Exception:
            pass
    chunks_text = format_chunks(row)
    record = {
        "family_id": row["family_id"], "dataset": row["dataset"],
        "document_id": row["document_id"], "question": row["question"],
        "reference_answer": row.get("reference_answer"),
        "selected_chunks": [
            {"rank": rank, "chunk_id": hit["chunk_id"], "document": hit["document"],
             "score": hit["score"]} for rank, hit in enumerate(row["text_hits"], 1)
        ],
        "raw_pass1": None, "raw_pass2": None, "final_evidence_description": None,
        "rejection_reason": None, "pass1_finish_reason": None, "finish_reason": None,
        "pass1_usage": None, "pass2_usage": None,
        "teacher_model": "Qwen/Qwen3.5-27B", "model_path": str(MODEL),
        "model_revision": "local checkpoint; no Hub revision metadata",
        "prompts": prompts, "prompt_hashes": prompt_hashes, "status": "in_progress",
    }
    start = time.time()
    source_ranks = row.get("retrieval_audit", {}).get("source_chunk_ranks", [])
    if not source_ranks:
        record["rejection_reason"] = "source_document_not_retrieved"
        record["status"] = "complete"
        record["wall_seconds"] = round(time.time() - start, 3)
        atomic_json(path, record)
        return "saved", index, record["rejection_reason"]
    try:
        pass1_input = (
            f"Question: {row['question']}\n\nRetrieved textual evidence:\n{chunks_text}\n\n"
            f"Instructions:\n{prompts['pass1']}"
        )
        raw1, finish1, usage1 = request_model(base_url, [{"role": "user", "content": pass1_input}])
        record.update(raw_pass1=raw1, pass1_finish_reason=finish1, pass1_usage=usage1)
        pass2_input = (
            f"Question: {row['question']}\n\nRetrieved textual evidence:\n{chunks_text}\n\n"
            f"Pass 1 description:\n{raw1}\n\n"
            f"Reference answer for consistency verification only; it is not textual evidence:\n"
            f"{row.get('reference_answer', '')}\n\nInstructions:\n{prompts['pass2']}"
        )
        raw2, finish2, usage2 = request_model(base_url, [{"role": "user", "content": pass2_input}])
        label, reason = parse_label(raw2, finish2)
        record.update(raw_pass2=raw2, finish_reason=finish2, pass2_usage=usage2,
                      final_evidence_description=label, rejection_reason=reason)
    except Exception as exc:
        record["rejection_reason"] = "request_error: " + repr(exc)
        record["error_traceback"] = traceback.format_exc()
    record["status"] = "complete"
    record["wall_seconds"] = round(time.time() - start, 3)
    atomic_json(path, record)
    return "saved", index, record["rejection_reason"]


def main():
    mode = os.environ.get("TEXT_MODE", "smoke")
    shard = int(os.environ.get("TEXT_TASK_ID", os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    shard_count = int(os.environ.get("TEXT_SHARDS", "1"))
    concurrency = int(os.environ.get("TEXT_CONCURRENCY", "8"))
    port = int(os.environ.get("VLLM_PORT", "8000"))
    rows = read_rows(mode)
    mine = [(index, row) for index, row in enumerate(rows) if index % shard_count == shard]
    records_dir = OUT / mode / "records"
    prompts = {
        "pass1": (PROMPTS / "pass1_blind_v1.txt").read_text(encoding="utf-8").strip(),
        "pass2": (PROMPTS / "pass2_gold_guided_v1.txt").read_text(encoding="utf-8").strip(),
    }
    prompt_hashes = {key: sha(value) for key, value in prompts.items()}
    base_url = f"http://127.0.0.1:{port}/v1"
    print(f"mode={mode} shard={shard}/{shard_count} count={len(mine)} concurrency={concurrency}", flush=True)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(process, index, row, records_dir, base_url, prompts, prompt_hashes)
                   for index, row in mine]
        for future in as_completed(futures):
            action, index, reason = future.result()
            print(f"{action} index={index} rejection={reason}", flush=True)


if __name__ == "__main__":
    main()
