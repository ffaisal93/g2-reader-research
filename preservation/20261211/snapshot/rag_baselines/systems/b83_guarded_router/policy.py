"""Frozen routing and output-validation policy for B83."""

from __future__ import annotations

import re


CALCULATION_PATTERN = re.compile(
    r"\b(difference|margin|how much (?:did|does|do|more|less)|outperform|"
    r"increase|decrease|improvement|ratio|average|sum|total)\b",
    re.IGNORECASE,
)
YES_NO_PATTERN = re.compile(
    r"^(is|are|does|do|did|was|were|can|could|has|have|had)\b",
    re.IGNORECASE,
)


def route_to_b82(question: str) -> bool:
    """Route explicit calculation/comparison questions, excluding yes/no forms."""
    stripped = question.strip()
    return not YES_NO_PATTERN.search(stripped) and bool(CALCULATION_PATTERN.search(stripped))


def has_repeated_ngrams(answer: str, n: int = 8, unique_ratio: float = 0.75) -> bool:
    words = re.findall(r"\w+", answer.lower())
    if len(words) < 40:
        return False
    grams = [tuple(words[index:index + n]) for index in range(len(words) - n + 1)]
    return bool(grams) and len(set(grams)) < unique_ratio * len(grams)


def reject_b82_output(answer: str, finish_reason: str | None) -> list[str]:
    reasons = []
    if finish_reason == "length":
        reasons.append("solve_hit_length_limit")
    if len(answer.split()) > 100:
        reasons.append("answer_over_100_words")
    if has_repeated_ngrams(answer):
        reasons.append("repeated_phrases")
    return reasons
