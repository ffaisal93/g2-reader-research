#!/usr/bin/env python3
"""Correct non-passing B75 visual evidence labels using grounded page images."""

import base64
import json
import mimetypes
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

from tokenizers import Tokenizer

import b75_vllm_smoke_worker as common


ROOT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
RUN = ROOT / "b75_qwen3vl32b_evidence_teacher_v1"
SOURCE = ROOT / "sft_1000_v2" / "manifest.jsonl"
RAW = RUN / "full" / "records"
AUDIT = RUN / "visual_audit" / "records"
OUT = RUN / "visual_correction" / "records"
MODEL = Path("/lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3.5-27B")

PROMPT = """Rewrite the evidence label so it is fully grounded in the supplied ground-truth relevant page images.

Use the audit finding as a correction checklist, not as evidence. Inspect the pixels yourself. Include only facts visibly supported by the supplied relevant images. Preserve exact entities, values, dates, units, rows, columns, legends, panels, and polarity. Cover every part of the question when the required facts are visible. If a necessary fact is absent or unreadable, state exactly what is missing rather than inventing it.

For arithmetic, counting, comparison, ranking, option-selection, or other derived questions, state only the visibly printed source inputs. Do not calculate or state the requested difference, total, count, percentage, winner, selected item, higher/lower conclusion, ranking, trend conclusion, or other inferred result. For a graph, describe the relevant plotted values or positions without converting them into the requested conclusion. A directly requested fact that is itself printed may be included.

The reference answer is interpretation metadata only and is never visual evidence. Do not mention it, the audit, correction, prompts, or training.

Return exactly two lines and nothing else:
evidence: [one coherent grounded evidence description]
reference: [the visible table, figure, panel, printed page, or original supplied image number plus visible title/heading]

Replace the brackets. If the supplied relevant pages cannot support the required evidence, return `evidence: reject` and use the reference line to identify the relevant page and missing or ambiguous evidence."""


def encode_image(path):
    image = Path(path)
    mime = mimetypes.guess_type(image.name)[0] or "image/jpeg"
    return "data:%s;base64,%s" % (
        mime, base64.b64encode(image.read_bytes()).decode("ascii")
    )


def request_correction(source, raw, audit, base_url):
    content = [{"type": "text", "text": "Question: " + source["question"]}]
    for position in source["relevant_positions"]:
        number = int(position) + 1
        path = raw["image_paths"][int(position)]
        content.append({"type": "text", "text": "Ground-truth relevant supplied image %d:" % number})
        content.append({"type": "image_url", "image_url": {"url": encode_image(path)}})
    original = raw.get("final_evidence_description") or raw.get("raw_pass2") or "No complete prior label."
    finding = audit.get("explanation") or audit.get("error") or raw.get("rejection_reason") or "No detailed audit finding."
    content.extend([
        {"type": "text", "text": "Prior evidence label:\n" + original},
        {"type": "text", "text": "Audit finding:\n" + finding},
        {"type": "text", "text": "Reference answer for question interpretation only: " + str(source["answer"])},
        {"type": "text", "text": PROMPT},
    ])
    body = {
        "model": "Qwen3.5-27B",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 550,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urlopen(request, timeout=900) as response:
        payload = json.load(response)
    choice = payload["choices"][0]
    return choice["message"].get("content", ""), choice.get("finish_reason"), payload.get("usage", {})


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".%d.tmp" % os.getpid())
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def correct_one(item, base_url, tokenizer):
    index, source = item
    output = OUT / ("%04d_%s.json" % (index, source["dataset"]))
    if output.exists():
        try:
            prior = json.loads(output.read_text(encoding="utf-8"))
            if prior.get("status") == "complete" and not prior.get("request_error"):
                return index, source["family_id"], "skipped", prior.get("rejection_reason"), 0.0
        except Exception:
            pass
    raw = json.loads((RAW / ("%04d_%s.json" % (index, source["dataset"]))).read_text(encoding="utf-8"))
    audit = json.loads((AUDIT / ("%04d_%s.json" % (index, source["dataset"]))).read_text(encoding="utf-8"))
    result = {
        "source_index": index,
        "family_id": source["family_id"],
        "dataset": source["dataset"],
        "split": source["split"],
        "question": source["question"],
        "image_paths": raw["image_paths"],
        "relevant_image_numbers": [int(p) + 1 for p in source["relevant_positions"]],
        "prior_evidence_description": raw.get("final_evidence_description"),
        "prior_rejection_reason": raw.get("rejection_reason"),
        "prior_audit": audit,
        "corrected_evidence_description": None,
        "raw_correction": None,
        "rejection_reason": None,
        "status": "in_progress",
        "teacher_model": "Qwen/Qwen3.5-27B",
        "model_path": str(MODEL),
    }
    started = time.time()
    try:
        response, finish, usage = request_correction(source, raw, audit, base_url)
        label, tokens, reason, length_note = common.parse_label(response, tokenizer)
        result.update({
            "raw_correction": response,
            "corrected_evidence_description": label,
            "finish_reason": finish,
            "usage": usage,
            "token_count": tokens,
            "length_note": length_note,
            "rejection_reason": reason,
        })
        if finish == "length":
            result["corrected_evidence_description"] = None
            result["rejection_reason"] = "truncated_output"
        result["status"] = "complete"
    except Exception as exc:
        result["status"] = "error"
        result["request_error"] = repr(exc)
        result["traceback"] = traceback.format_exc()
    result["wall_seconds"] = round(time.time() - started, 3)
    atomic_json(output, result)
    return index, source["family_id"], result["status"], result.get("rejection_reason"), result["wall_seconds"]


def main():
    task_id = int(os.environ["CORRECTION_TASK_ID"])
    task_count = int(os.environ.get("CORRECTION_SHARDS", "4"))
    concurrency = int(os.environ.get("CORRECTION_CONCURRENCY", "8"))
    port = int(os.environ.get("VLLM_PORT", "8000"))
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    rows = [json.loads(line) for line in SOURCE.open(encoding="utf-8")]
    targets = []
    for index, source in enumerate(rows):
        audit_path = AUDIT / ("%04d_%s.json" % (index, source["dataset"]))
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("verdict") != "pass" or audit.get("status") == "error":
            targets.append((index, source))
    mine = [item for item in targets if item[0] % task_count == task_id]
    OUT.mkdir(parents=True, exist_ok=True)
    print("correction_task=%d/%d targets=%d mine=%d concurrency=%d" %
          (task_id, task_count, len(targets), len(mine), concurrency), flush=True)
    counts = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(correct_one, item, "http://127.0.0.1:%d/v1" % port, tokenizer)
                   for item in mine]
        for completed, future in enumerate(as_completed(futures), 1):
            index, family_id, status, reason, seconds = future.result()
            key = reason or status
            counts[key] = counts.get(key, 0) + 1
            print("corrected index=%d family_id=%s status=%s reason=%s seconds=%s progress=%d/%d" %
                  (index, family_id, status, reason, seconds, completed, len(mine)), flush=True)
    print("DONE correction_task=%d counts=%s" % (task_id, json.dumps(counts, sort_keys=True)), flush=True)


if __name__ == "__main__":
    main()
