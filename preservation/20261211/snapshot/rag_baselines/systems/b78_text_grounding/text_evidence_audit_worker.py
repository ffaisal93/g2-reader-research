#!/usr/bin/env python3
"""Audit candidate B78 text evidence labels against their seven chunks."""

import hashlib
import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
TEACHER = ROOT / "b78_text_evidence_teacher_v1"
MANIFEST = ROOT / "b78_b5_text_records_v1" / "text_manifest.jsonl"

AUDIT_PROMPT = """Audit the proposed textual evidence label against the question, reference answer, and seven retrieved chunks.

Return PASS only when all of the following hold:
1. Every factual statement, entity, number, unit, polarity, and comparison direction in the evidence is explicitly supported by the retrieved chunks.
2. The evidence addresses the intended question context identified by the reference answer. Plausible facts from another paper, dataset, model, experiment, or entity fail.
3. The reference names a figure, table, section, page marker, or distinctive phrase visible in the chunks and contains no opaque document, family, or chunk ID.
4. For a derived question, the label states source facts without calculating or stating the final derived answer.
5. The label contains exactly one evidence line and one reference line.

The reference answer is consistency metadata, not evidence. Missing facts cannot be supplied from it. If any condition fails, return FAIL.
Return exactly one JSON object and nothing else:
{"verdict":"PASS or FAIL","reason":"brief concrete reason"}"""


def request_model(base_url, prompt):
    body = {
        "model": "Qwen3.5-27B",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 400,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urlopen(request, timeout=1200) as response:
        result = json.load(response)
    choice = result["choices"][0]
    return choice["message"].get("content", ""), choice.get("finish_reason"), result.get("usage", {})


def parse_json(raw):
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    value = json.loads(text)
    verdict = str(value.get("verdict", "")).upper()
    reason = str(value.get("reason", "")).strip()
    if verdict not in {"PASS", "FAIL"} or not reason:
        raise ValueError("invalid audit JSON")
    return verdict, reason


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def process(index, record, retrieval, output, base_url, prompt_hash):
    path = output / f"{index:04d}_{record['dataset']}.json"
    if path.exists():
        try:
            prior = json.loads(path.read_text())
            if prior.get("status") == "complete" and prior.get("prompt_hash") == prompt_hash:
                return "skip", index, prior.get("verdict")
        except Exception:
            pass
    chunks = "\n\n".join(
        f"===== Retrieved rank {rank} =====\n{hit['text']}"
        for rank, hit in enumerate(retrieval["text_hits"], 1)
    )
    prompt = (
        f"Question: {record['question']}\n\n"
        f"Reference answer for context checking only: {record.get('reference_answer', '')}\n\n"
        f"Proposed label:\n{record['final_evidence_description']}\n\n"
        f"Retrieved chunks:\n{chunks}\n\nAudit instructions:\n{AUDIT_PROMPT}"
    )
    result = {
        "family_id": record["family_id"], "dataset": record["dataset"],
        "source_record_index": index, "proposed_label": record["final_evidence_description"],
        "verdict": None, "reason": None, "raw_audit": None,
        "finish_reason": None, "usage": None, "prompt_hash": prompt_hash,
        "status": "in_progress",
    }
    start = time.time()
    try:
        raw, finish, usage = request_model(base_url, prompt)
        result.update(raw_audit=raw, finish_reason=finish, usage=usage)
        if finish == "length":
            result.update(verdict="FAIL", reason="audit_truncated")
        else:
            verdict, reason = parse_json(raw)
            result.update(verdict=verdict, reason=reason)
    except Exception as exc:
        result.update(verdict="FAIL", reason="audit_request_or_parse_error: " + repr(exc),
                      error_traceback=traceback.format_exc())
    result["status"] = "complete"
    result["wall_seconds"] = round(time.time() - start, 3)
    atomic_json(path, result)
    return "saved", index, result["verdict"]


def main():
    task = int(os.environ.get("AUDIT_TASK_ID", os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    shards = int(os.environ.get("AUDIT_SHARDS", "4"))
    concurrency = int(os.environ.get("AUDIT_CONCURRENCY", "8"))
    base_url = f"http://127.0.0.1:{os.environ.get('VLLM_PORT', '8000')}/v1"
    retrieval = {row["family_id"]: row for row in map(json.loads, MANIFEST.open())}
    all_records = []
    for path in sorted((TEACHER / "full" / "records").glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("final_evidence_description"):
            all_records.append(record)
    mine = [(index, record) for index, record in enumerate(all_records) if index % shards == task]
    output = TEACHER / "audit" / "records"
    prompt_hash = hashlib.sha256(AUDIT_PROMPT.encode()).hexdigest()
    print(f"task={task}/{shards} candidates={len(all_records)} mine={len(mine)}", flush=True)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(process, index, record, retrieval[record["family_id"]],
                               output, base_url, prompt_hash) for index, record in mine]
        for future in as_completed(futures):
            action, index, verdict = future.result()
            print(f"{action} index={index} verdict={verdict}", flush=True)


if __name__ == "__main__":
    main()
