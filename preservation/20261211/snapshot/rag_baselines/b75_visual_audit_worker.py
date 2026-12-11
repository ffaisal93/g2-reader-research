#!/usr/bin/env python3
"""Visually audit one resumable shard of B75 evidence labels."""

import base64
import json
import mimetypes
import os
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
RUN = ROOT / "b75_qwen3vl32b_evidence_teacher_v1"
SOURCE = ROOT / "sft_1000_v2" / "manifest.jsonl"
RAW = RUN / "full" / "records"
LABEL_DIR = Path(os.environ.get("AUDIT_LABEL_DIR", str(RAW)))
OUT = Path(os.environ.get("AUDIT_OUTPUT_DIR", str(RUN / "visual_audit" / "records")))
LABEL_FIELD = os.environ.get("AUDIT_LABEL_FIELD", "final_evidence_description")

PROMPT = """You are auditing one evidence-description training label against the ground-truth relevant document image(s). Inspect the pixels yourself.

Judge four things separately:
1. page_selection: Does the label point to the manifest's ground-truth relevant supplied image(s), or to a visible table, figure, panel, title, or printed page on those images? If it explicitly cites a supplied image number outside the manifest list, mark it incorrect. A correct printed locator is acceptable when it omits an image number.
2. factual_grounding: Is every factual claim in the evidence label visibly supported by the cited/relevant supplied image(s), with correct entities, numbers, units, dates, rows, columns, legends, and polarity? Do not treat the reference answer as visual evidence.
3. completeness: Does the label contain the visible source facts needed by a separate reasoner to answer every part of the question? If the pages lack a required fact, the label should say so.
4. derived_answer_leakage: For arithmetic, counting, comparison, ranking, option selection, or inference questions, does the label perform or state the requested final result instead of stopping at source facts? Direct extraction of a visibly printed requested fact is allowed.

The manifest image numbers are the ground-truth relevant pages. The reference answer identifies the intended question interpretation only; never use it to excuse a fact absent from those pages.

Return one JSON object only, with exactly these keys and allowed values:
{"page_selection":"correct|incorrect|uncertain","factual_grounding":"supported|partial|unsupported|uncertain","completeness":"sufficient|incomplete|uncertain","derived_answer_leakage":true,"verdict":"pass|fail|review","relevant_image_numbers":[1],"explanation":"brief concrete reason"}

Use verdict pass only when page selection is correct, grounding is supported, completeness is sufficient, and derived_answer_leakage is false. Use fail for a clear defect and review only when pixels are genuinely unreadable or ambiguous."""


def encode_image(path):
    image = Path(path)
    mime = mimetypes.guess_type(image.name)[0] or "image/jpeg"
    return "data:%s;base64,%s" % (
        mime, base64.b64encode(image.read_bytes()).decode("ascii")
    )


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("No JSON object in response")
    candidate = text[start:end + 1]
    try:
        result = json.loads(candidate)
    except json.JSONDecodeError:
        # Some otherwise valid responses contain LaTeX-style backslashes in the
        # explanation. Escape only backslashes that are illegal in JSON strings.
        candidate = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', candidate)
        result = json.loads(candidate)
    required = {
        "page_selection", "factual_grounding", "completeness",
        "derived_answer_leakage", "verdict", "relevant_image_numbers", "explanation",
    }
    if set(result) == required - {"verdict"}:
        result["verdict"] = (
            "pass" if result["page_selection"] == "correct"
            and result["factual_grounding"] == "supported"
            and result["completeness"] == "sufficient"
            and result["derived_answer_leakage"] is False
            else "fail"
        )
    if set(result) != required:
        raise ValueError("Unexpected JSON keys: %s" % sorted(result))
    if result["page_selection"] not in ("correct", "incorrect", "uncertain"):
        raise ValueError("Invalid page_selection")
    if result["factual_grounding"] not in ("supported", "partial", "unsupported", "uncertain"):
        raise ValueError("Invalid factual_grounding")
    if result["completeness"] not in ("sufficient", "incomplete", "uncertain"):
        raise ValueError("Invalid completeness")
    if not isinstance(result["derived_answer_leakage"], bool):
        raise ValueError("Invalid derived_answer_leakage")
    if result["verdict"] not in ("pass", "fail", "review"):
        raise ValueError("Invalid verdict")
    if not isinstance(result["relevant_image_numbers"], list):
        raise ValueError("Invalid relevant_image_numbers")
    return result


def request_audit(source, raw, base_url):
    known = [int(position) + 1 for position in source.get("relevant_positions", [])]
    content = [{"type": "text", "text": "Question: " + source["question"]}]
    for position in source.get("relevant_positions", []):
        number = int(position) + 1
        path = raw["image_paths"][int(position)]
        content.append({"type": "text", "text": "Ground-truth relevant supplied image %d:" % number})
        content.append({"type": "image_url", "image_url": {"url": encode_image(path)}})
    content.extend([
        {"type": "text", "text": "Evidence label to audit:\n" + raw[LABEL_FIELD]},
        {"type": "text", "text": "Manifest relevant image numbers: " + json.dumps(known)},
        {"type": "text", "text": "Reference answer for interpretation only: " + str(source["answer"])},
        {"type": "text", "text": PROMPT},
    ])
    body = {
        "model": "Qwen3.5-27B",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 420,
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
    raw_text = choice["message"].get("content", "")
    return parse_json(raw_text), raw_text, choice.get("finish_reason"), payload.get("usage", {})


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".%d.tmp" % os.getpid())
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def audit_one(item, base_url):
    index, source = item
    out_path = OUT / ("%04d_%s.json" % (index, source["dataset"]))
    if out_path.exists():
        try:
            prior = json.loads(out_path.read_text(encoding="utf-8"))
            if prior.get("status") == "complete" and not prior.get("error"):
                return index, source["family_id"], "skipped", prior.get("verdict"), 0.0
        except Exception:
            pass
    raw_path = LABEL_DIR / ("%04d_%s.json" % (index, source["dataset"]))
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    result = {
        "source_index": index,
        "family_id": source["family_id"],
        "dataset": source["dataset"],
        "split": source["split"],
        "manifest_relevant_image_numbers": [int(p) + 1 for p in source.get("relevant_positions", [])],
        "evidence_label": raw.get(LABEL_FIELD),
        "status": "in_progress",
    }
    started = time.time()
    try:
        if not raw.get(LABEL_FIELD):
            result.update({
                "page_selection": "uncertain",
                "factual_grounding": "uncertain",
                "completeness": "uncertain",
                "derived_answer_leakage": False,
                "verdict": "excluded",
                "relevant_image_numbers": [],
                "explanation": "Generation record was already rejected: " + str(raw.get("rejection_reason")),
                "finish_reason": "not_run",
            })
        else:
            audit, response, finish, usage = request_audit(source, raw, base_url)
            result.update(audit)
            result["raw_verifier_response"] = response
            result["finish_reason"] = finish
            result["usage"] = usage
        result["status"] = "complete"
    except Exception as exc:
        result["status"] = "error"
        result["error"] = repr(exc)
        result["traceback"] = traceback.format_exc()
    result["wall_seconds"] = round(time.time() - started, 3)
    atomic_json(out_path, result)
    return index, source["family_id"], result["status"], result.get("verdict"), result["wall_seconds"]


def main():
    task_id = int(os.environ["AUDIT_TASK_ID"])
    task_count = int(os.environ.get("AUDIT_SHARDS", "4"))
    concurrency = int(os.environ.get("AUDIT_CONCURRENCY", "8"))
    port = int(os.environ.get("VLLM_PORT", "8000"))
    rows = [json.loads(line) for line in SOURCE.open(encoding="utf-8")]
    if os.environ.get("AUDIT_ONLY_ACCEPTED_LABELS") == "1":
        mine = []
        for i, row in enumerate(rows):
            if i % task_count != task_id:
                continue
            path = LABEL_DIR / ("%04d_%s.json" % (i, row["dataset"]))
            try:
                label_record = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if label_record.get(LABEL_FIELD):
                mine.append((i, row))
    elif os.environ.get("AUDIT_RETRY_ERRORS") == "1":
        mine = []
        for i, row in enumerate(rows):
            path = OUT / ("%04d_%s.json" % (i, row["dataset"]))
            try:
                prior = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                prior = {"status": "error"}
            if prior.get("status") == "error":
                mine.append((i, row))
    else:
        mine = [(i, row) for i, row in enumerate(rows) if i % task_count == task_id]
    OUT.mkdir(parents=True, exist_ok=True)
    print("audit_task=%d/%d examples=%d concurrency=%d" % (task_id, task_count, len(mine), concurrency), flush=True)
    counts = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(audit_one, item, "http://127.0.0.1:%d/v1" % port) for item in mine]
        for completed, future in enumerate(as_completed(futures), 1):
            index, family_id, status, verdict, seconds = future.result()
            key = verdict or status
            counts[key] = counts.get(key, 0) + 1
            print("audited index=%d family_id=%s status=%s verdict=%s seconds=%s progress=%d/%d" %
                  (index, family_id, status, verdict, seconds, completed, len(mine)), flush=True)
    print("DONE audit_task=%d counts=%s" % (task_id, json.dumps(counts, sort_keys=True)), flush=True)


if __name__ == "__main__":
    main()
