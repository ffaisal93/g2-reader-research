#!/usr/bin/env python3
"""Send one five-page example to the local OpenAI-compatible vLLM endpoint."""
import argparse
import base64
import json
import mimetypes
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
MANIFEST = ROOT / "sft_1000/manifest.jsonl"
OLD = "/mnt/maxtox-nfs-student/zff/generate_data/evidence_family_training/data/sft_1000"
NEW = str(ROOT / "sft_1000")
DEFAULT_PROMPT = (
    "Inspect all five supplied pages in their original order. Select only the page "
    "that visibly supports the question and ignore distractors. Describe the relevant "
    "visible facts in natural prose, preserving names, values, units, and bindings. "
    "For arithmetic or other derived questions, state the source facts without doing "
    "the calculation or giving the derived answer. State whether the evidence is sufficient. "
    "Return exactly two lines: evidence: [250–350 token evidence description] and "
    "reference: [visible table, figure, panel, or page locator]. Replace the bracketed "
    "guidance and omit the brackets. Count only the evidence text, excluding the labels "
    "and reference line. If no printed locator is visible, give the supplied image number "
    "and a visible title or heading."
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=int, default=0, help="zero-based row in manifest.jsonl")
    ap.add_argument("--family-id", help="select a manifest row by family_id instead")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="instruction sent after the question")
    ap.add_argument("--prompt-file", help="read the instruction from a UTF-8 file")
    ap.add_argument("--include-reference", action="store_true", help="include the answer as verification information (Pass 2)")
    ap.add_argument("--blind-description", help="Pass 1 description to include in Pass 2")
    ap.add_argument("--blind-file", help="read the Pass 1 description from a UTF-8 file")
    ap.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--max-tokens", type=int, default=500)
    ap.add_argument("--min-tokens", type=int, default=0, help="vLLM minimum generated token count (may cause repeated output; prefer post-generation length checks)")
    args = ap.parse_args()

    rows = [json.loads(line) for line in MANIFEST.open()]
    if args.family_id:
        row = next(r for r in rows if r["family_id"] == args.family_id)
    else:
        row = rows[args.index]
    prompt = Path(args.prompt_file).read_text() if args.prompt_file else args.prompt

    paths = [p.replace(OLD, NEW, 1) if p.startswith(OLD) else p for p in row["image_paths"]]
    if len(paths) != 5:
        raise ValueError(f"Expected five images, found {len(paths)}")
    content = [{"type": "text", "text": "Question: " + row["question"]}]
    for p in paths:
        image = Path(p)
        if not image.is_file():
            raise FileNotFoundError(image)
        mime = mimetypes.guess_type(image.name)[0] or "image/jpeg"
        encoded = base64.b64encode(image.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
    blind_description = Path(args.blind_file).read_text() if args.blind_file else args.blind_description
    if blind_description:
        content.append({"type": "text", "text": "Pass 1 description: " + blind_description})
    if args.include_reference:
        content.append({
            "type": "text",
            "text": "Reference answer for consistency verification only; it is not visual evidence: " + row["answer"],
        })
    content.append({"type": "text", "text": prompt})
    body = {
        "model": "Qwen3.5-27B",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "min_tokens": args.min_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    print(json.dumps({"family_id": row["family_id"], "dataset": row["dataset"], "question": row["question"], "image_paths": paths}, ensure_ascii=False), flush=True)
    with urlopen(req, timeout=900) as response:
        result = json.load(response)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    content = result["choices"][0]["message"].get("content", "")
    lines = content.strip().splitlines()
    valid_format = (
        len(lines) == 2
        and lines[0].startswith("evidence:")
        and lines[1].startswith("reference:")
        and sum(line.startswith("evidence:") for line in lines) == 1
        and sum(line.startswith("reference:") for line in lines) == 1
    )
    print(
        "FORMAT_VALIDATION=" + ("PASS" if valid_format else "FAIL: expected exactly one evidence line followed by one reference line"),
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
