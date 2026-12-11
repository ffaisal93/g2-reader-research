#!/usr/bin/env python3
"""Export accepted B75 teacher records to final SFT JSONL files and audit them."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median


ROOT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
SOURCE = ROOT / "sft_1000_v2" / "manifest.jsonl"
RUN = ROOT / "b75_qwen3vl32b_evidence_teacher_v1"
RECORDS = RUN / "full" / "records"
SFT = RUN / "sft"
PROMPTS = RUN / "smoke" / "prompts"

SYSTEM = (
    "Inspect the five supplied document pages and describe only the visible evidence "
    "needed to answer the question. Preserve exact entity, row, column, panel, date, "
    "unit, and comparison bindings. For a derived question, state the source facts "
    "without calculating or selecting the final answer. Return exactly two lines: "
    "evidence: [grounded evidence description] and reference: [visible table, figure, "
    "panel, page, image, title, or section locator]."
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def sft_record(raw):
    content = []
    for number, image_path in enumerate(raw["image_paths"], start=1):
        content.extend([
            {"type": "text", "text": f"Image {number}:"},
            {"type": "image", "image": image_path},
        ])
    content.append({"type": "text", "text": "Question: " + raw["question"]})
    return {
        "family_id": raw["family_id"],
        "dataset": raw["dataset"],
        "split": raw["split"],
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": content},
            {"role": "assistant", "content": [
                {"type": "text", "text": raw["final_evidence_description"]}
            ]},
        ],
    }


def main():
    source_rows = [json.loads(line) for line in SOURCE.open(encoding="utf-8")]
    raw_files = sorted(RECORDS.glob("*.json"))
    if len(source_rows) != 1100 or len(raw_files) != 1100:
        raise SystemExit(
            f"Expected 1100 source rows and records; got {len(source_rows)} and {len(raw_files)}"
        )

    records = [json.loads(path.read_text(encoding="utf-8")) for path in raw_files]
    source_ids = [row["family_id"] for row in source_rows]
    record_ids = [row["family_id"] for row in records]
    if len(set(record_ids)) != 1100 or set(source_ids) != set(record_ids):
        raise SystemExit("Raw records do not map one-to-one to the source manifest")

    source_counts = Counter((row["split"], row["dataset"]) for row in records)
    rejection_reasons = Counter(
        row["rejection_reason"] for row in records if row.get("rejection_reason")
    )
    accepted = [row for row in records if row.get("final_evidence_description") is not None]
    rejected = [row for row in records if row.get("final_evidence_description") is None]
    accepted_counts = Counter((row["split"], row["dataset"]) for row in accepted)

    errors = []
    answer_leaks = []
    derived_pattern = re.compile(
        r"\b(difference|total|how many|how much|percent(?:age)?|average|mean|ratio|"
        r"rank|ranking|highest|lowest|most|least|increase|decrease|combined|sum)\b",
        re.IGNORECASE,
    )
    for row in accepted:
        label = row["final_evidence_description"]
        lines = label.splitlines()
        if len(lines) != 2 or not lines[0].startswith("evidence: ") or not lines[1].startswith("reference: "):
            errors.append(f"{row['family_id']}: invalid assistant format")
        if len(row["image_paths"]) != 5:
            errors.append(f"{row['family_id']}: does not have five images")
        for path in row["image_paths"]:
            if not Path(path).is_file():
                errors.append(f"{row['family_id']}: missing image {path}")
        # A conservative, reproducible leakage check: flag a complete reference-answer
        # string copied into the evidence for questions that request a derived result.
        answer = " ".join(str(row["reference_answer"]).lower().split())
        evidence = " ".join(lines[0][len("evidence: "):].lower().split())
        if derived_pattern.search(row["question"]) and len(answer) >= 3 and answer in evidence:
            answer_leaks.append(row["family_id"])

    if errors:
        raise SystemExit("Final validation failed:\n" + "\n".join(errors[:50]))

    SFT.mkdir(parents=True, exist_ok=True)
    output_paths = {split: SFT / f"{split}.jsonl" for split in ("train", "validation")}
    for split, path in output_paths.items():
        with path.open("w", encoding="utf-8") as stream:
            for row in accepted:
                if row["split"] == split:
                    stream.write(json.dumps(sft_record(row), ensure_ascii=False) + "\n")

    token_counts = [int(row["token_count"]) for row in accepted]
    length_notes = Counter(row.get("length_note") or "within_preferred_range" for row in accepted)
    prompt_hashes = {json.dumps(row["prompt_hashes"], sort_keys=True) for row in records}
    models = {(row["teacher_model"], row["model_revision"], row["model_path"]) for row in records}
    if len(prompt_hashes) != 1 or len(models) != 1:
        raise SystemExit("Teacher or prompt metadata varies across raw records")
    model, revision, model_path = next(iter(models))

    def nested(counter):
        return {
            split: {dataset: counter[(split, dataset)] for dataset in sorted({r["dataset"] for r in records})}
            for split in ("train", "validation")
        }

    audit = {
        "status": "PASS" if not answer_leaks else "FAIL",
        "source_manifest": str(SOURCE),
        "raw_records": len(records),
        "source_counts_by_split_and_dataset": nested(source_counts),
        "accepted_records": len(accepted),
        "accepted_counts_by_split_and_dataset": nested(accepted_counts),
        "rejected_records": len(rejected),
        "rejection_counts_by_reason": dict(sorted(rejection_reasons.items())),
        "rejected_family_ids": [row["family_id"] for row in rejected],
        "image_missing_count": 0,
        "token_length_distribution": {
            "count": len(token_counts),
            "minimum": min(token_counts),
            "p25": round(percentile(token_counts, 0.25), 2),
            "median": median(token_counts),
            "mean": round(mean(token_counts), 2),
            "p75": round(percentile(token_counts, 0.75), 2),
            "maximum": max(token_counts),
            "length_notes": dict(sorted(length_notes.items())),
        },
        "derived_answer_leakage_count": len(answer_leaks),
        "derived_answer_leakage_family_ids": answer_leaks,
        "derived_answer_leakage_check": "exact normalized reference-answer match in evidence for keyword-identified derived questions",
        "truncated_output_count": rejection_reasons.get("truncated_output", 0),
        "teacher_model": model,
        "model_revision": revision,
        "model_path": model_path,
        "prompt_hashes": json.loads(next(iter(prompt_hashes))),
        "sha256": {
            "source_manifest": sha256_file(SOURCE),
            "pass1_prompt": sha256_file(PROMPTS / "pass1_blind_v1.txt"),
            "pass2_prompt": sha256_file(PROMPTS / "pass2_gold_guided_v1.txt"),
            "train.jsonl": sha256_file(output_paths["train"]),
            "validation.jsonl": sha256_file(output_paths["validation"]),
        },
        "papertab_records": sum(row["dataset"].lower() == "papertab" for row in records),
    }
    (RUN / "AUDIT.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
