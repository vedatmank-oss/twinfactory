"""Fixed prompt templates (Task 5). Every variant demands one JSON object.

Variants
  direct     answer immediately
  cot        think step by step, then the JSON object
  enumerate  list every link first ("links"), then answer from that list. The links are scored
             against the true edge list, which separates perception errors from reasoning errors
  blind      text only, no image (used by the blind-baseline gate)
"""
from __future__ import annotations

from twinfactory.evaluate.adapters.base import Prompt
from twinfactory.schemas import QAItem

VARIANTS = ("direct", "cot", "enumerate", "blind")

SYSTEM = (
    "You are an expert at reading network diagrams, which show labelled nodes joined by links "
    "(lines, sometimes with arrowheads and numbers). Read the picture carefully and answer "
    "exactly what is asked. Reply only in the requested JSON format."
)
SYSTEM_BLIND = (
    "You will be asked a question about a network diagram, but you cannot see the diagram. "
    "Make your single best guess anyway. Reply only in the requested JSON format."
)

_JSON_DIRECT = (
    "Reply with a single JSON object and nothing else:\n"
    '{"answer": <your answer>, "confidence": <number from 0 to 1>}'
)
_JSON_COT = (
    "Think step by step, briefly. Then finish with a single JSON object on its own final line:\n"
    '{"answer": <your answer>, "confidence": <number from 0 to 1>}'
)
_JSON_ENUM = (
    "First list every link you can see as [label, label] pairs (for an arrow, give [from, to]). "
    "Then answer the question using only that list. Reply with a single JSON object and nothing "
    "else:\n"
    '{"links": [[<label>, <label>], ...], "answer": <your answer>, "confidence": <number from 0 to 1>}'
)


def build_prompt(item: QAItem, variant: str = "direct") -> Prompt:
    if variant not in VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}")
    hint = item.meta.get("answer_hint", "")
    intro = "Look at the network diagram in the image and answer the question." if variant != "blind" \
        else "Answer the question about the network diagram."
    tail = {"direct": _JSON_DIRECT, "blind": _JSON_DIRECT, "cot": _JSON_COT, "enumerate": _JSON_ENUM}[variant]
    user = f"{intro}\n\nQuestion: {item.question}\n\n{hint}\n{tail}"
    return Prompt(SYSTEM_BLIND if variant == "blind" else SYSTEM, user)


def max_tokens_for(item: QAItem, variant: str, base: int | None) -> int:
    """Token budget. A per-model `max_tokens` (cfg) wins, but never below what the variant needs."""
    need = {"direct": 256, "blind": 256, "cot": 2048, "enumerate": 2048}[variant]
    if item.answer_type == "edge_list":
        need = max(need, 1500)
    return max(need, base or 0)
