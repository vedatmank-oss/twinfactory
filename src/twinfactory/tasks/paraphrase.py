"""Wording variety without touching answers.

Templates carry several wordings (picked deterministically). If you later let an LLM reword a
question, run its output through preserves_content() and drop any rewrite that fails.
"""
from __future__ import annotations

import random
import re


def pick_variant(texts: list[str], rng: random.Random) -> str:
    return rng.choice(texts)


def _find_labels(text: str, labels: list[str]) -> set[str]:
    found = set()
    for lab in labels:
        if re.search(rf"(?<![A-Za-z0-9\-]){re.escape(lab)}(?![A-Za-z0-9\-])", text):
            found.add(lab)
    return found


def preserves_content(original: str, candidate: str, labels: list[str]) -> bool:
    """True if the candidate mentions the same node labels and the same numbers as the original."""
    if _find_labels(original, labels) != _find_labels(candidate, labels):
        return False
    nums = lambda t: sorted(re.findall(r"\d+", re.sub(r"[A-Za-z]+-\d+", "", t)))  # noqa: E731
    return nums(original) == nums(candidate)
