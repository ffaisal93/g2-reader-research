"""Frozen answer prompt and HTTP retry helper for evaluation."""

from __future__ import annotations

import time

import requests


SYSTEM = (
    "Answer the question using only the supplied document-page images. Select the relevant "
    "page or pages, ignore distractors, and perform any required comparison, counting, "
    "arithmetic, or multi-step reasoning. Answer every requested part once. Return only the "
    "concise final answer."
)


def post_with_retries(endpoint: str, payload: dict) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = requests.post(endpoint, json=payload, timeout=900)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last_error = error
            if attempt < 2:
                time.sleep(2**attempt)
    raise RuntimeError(f"request failed: {last_error}") from last_error
