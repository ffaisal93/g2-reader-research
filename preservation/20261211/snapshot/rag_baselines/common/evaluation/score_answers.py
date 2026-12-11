"""Deterministic answer normalization and token F1."""

from __future__ import annotations

import ast
import re
import string
from collections import Counter


def _references(value) -> list[str]:
    if isinstance(value, list):
        out = []
        for item in value:
            out.append(str(item.get("answer", "")) if isinstance(item, dict) else str(item))
        return [x for x in out if x]
    if isinstance(value, dict):
        return [str(value.get("answer", ""))]
    text = str(value or "").strip()
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return [text]
    if parsed == value:
        return [text]
    return _references(parsed)


def normalize_answer(value) -> str:
    def normalize_one(text: str) -> str:
        text = str(text).lower()
        text = "".join(" " if char in string.punctuation else char for char in text)
        text = re.sub(r"\b(a|an|the)\b", " ", text)
        return " ".join(text.split())
    refs = _references(value)
    return normalize_one(refs[0] if refs else "")


def _f1(candidate: str, reference: str) -> float:
    predicted = normalize_answer(candidate).split()
    gold = normalize_answer(reference).split()
    if not predicted or not gold:
        return float(predicted == gold)
    common = Counter(predicted) & Counter(gold)
    overlap = sum(common.values())
    if not overlap:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def word_f1(candidate, reference) -> float:
    refs = _references(reference)
    return max((_f1(str(candidate), ref) for ref in refs), default=0.0)


def exact_match(candidate, reference) -> bool:
    normalized = normalize_answer(candidate)
    return any(normalized == normalize_answer(ref) for ref in _references(reference))
