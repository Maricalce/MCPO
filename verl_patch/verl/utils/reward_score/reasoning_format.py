"""Shared parsing helpers for reasoning-envelope rewards."""

from __future__ import annotations

import os
import re


def reasoning_tags_required() -> bool:
    """Whether LRM-style ``<think>``/``<answer>`` output is mandatory."""
    return os.environ.get("MCPO_REQUIRE_REASONING_TAGS", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def extract_reasoning_envelope(text: str) -> tuple[str, str, bool]:
    """Return the last complete think/answer pair and whether it is well ordered."""
    text = text or ""
    think_matches = list(re.finditer(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE))
    answer_matches = list(re.finditer(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE))
    if not think_matches or not answer_matches:
        return "", "", False
    think = think_matches[-1]
    answer = answer_matches[-1]
    valid = think.start() < think.end() <= answer.start() < answer.end()
    if not valid:
        return "", "", False
    return think.group(1).strip(), answer.group(1).strip(), True


def answer_for_verifier(text: str, *, require_tags: bool | None = None) -> tuple[str, bool]:
    """Return verifier-visible answer text, with legacy fallback when tags are optional."""
    if require_tags is None:
        require_tags = reasoning_tags_required()
    _, answer, valid = extract_reasoning_envelope(text)
    if valid:
        return answer, True
    if require_tags:
        return "", False
    return (text or "").strip(), True
