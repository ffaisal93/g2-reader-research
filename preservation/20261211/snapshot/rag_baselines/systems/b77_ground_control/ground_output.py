"""Normalize evidence-grounding output while preserving the native response."""

from __future__ import annotations

import re


def normalize_ground_record(raw: str) -> dict:
    raw = str(raw or "").strip()
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    native = (
        len(lines) == 2
        and lines[0].lower().startswith("evidence:")
        and lines[1].lower().startswith("reference:")
    )
    evidence = ""
    reference = ""
    match = re.search(
        r"(?is)\bevidence\s*:\s*(.*?)(?:\n\s*reference\s*:|\breference\s*:)\s*(.*)$",
        raw,
    )
    if match:
        evidence = " ".join(match.group(1).split())
        reference = " ".join(match.group(2).split())
    elif lines:
        first = re.sub(r"(?i)^evidence\s*:\s*", "", lines[0]).strip()
        evidence = " ".join(first.split())
    answer = f"evidence: {evidence}\nreference: {reference}"
    usable = bool(evidence and reference)
    return {
        "raw_answer": raw,
        "answer": answer,
        "ground_format_native": native,
        "ground_format_repaired": usable and not native,
        "ground_format_valid": usable,
    }
