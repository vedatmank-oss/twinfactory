"""Prompt templates for TwinFactory VLM evaluation."""

from __future__ import annotations

from dataclasses import dataclass

JSON_SCHEMA_INSTRUCTION = (
    'Respond with a JSON object matching exactly this schema: '
    '{"answer": <your answer>, "confidence": <float between 0.0 and 1.0>}.'
)

ANSWER_FORMAT_HINTS: dict[str, str] = {
    "int": "Provide an integer for 'answer' (for example: 4).",
    "float": "Provide a number for 'answer' (for example: 3.5).",
    "bool": "Provide a JSON boolean true or false for 'answer'.",
    "str": "Provide a concise string for 'answer' matching the exact node or label name.",
    "edge_list": (
        "Provide 'answer' as a JSON list of [source, target] node-label pairs, "
        'for example: [["A", "B"], ["B", "C"]].'
    ),
}


@dataclass(frozen=True)
class PromptVariant:
    """Definition of a reusable system-prompt strategy."""

    name: str
    system_prompt: str


PROMPT_VARIANTS: dict[str, PromptVariant] = {
    "strict_json": PromptVariant(
        name="strict_json",
        system_prompt=(
            "You are an expert network-diagram analyst. "
            "Inspect the image carefully and answer the question accurately. "
            f"{JSON_SCHEMA_INSTRUCTION} "
            "Output ONLY the JSON object with no extra text or markdown."
        ),
    ),
    "cot_json": PromptVariant(
        name="cot_json",
        system_prompt=(
            "You are an expert network-diagram analyst. "
            "Think step by step before answering: first read every node label and trace "
            "each connection visually, ignoring crossings that do not have a junction, "
            "then compute the answer. "
            f"End your response with a single JSON object: {JSON_SCHEMA_INSTRUCTION}"
        ),
    ),
    "verified_cot_json": PromptVariant(
        name="verified_cot_json",
        system_prompt=(
            "You are an expert network-diagram analyst. "
            "Think step by step: list the relevant nodes and edges you observe, "
            "double-check directions, weights, and parallel links, and verify your final result. "
            f"Finish with a single valid JSON object: {JSON_SCHEMA_INSTRUCTION}"
        ),
    ),
}


def get_prompt_variant(name: str) -> PromptVariant:
    """Return a registered prompt variant by name."""
    if name not in PROMPT_VARIANTS:
        available = ", ".join(sorted(PROMPT_VARIANTS))
        raise ValueError(f"Unknown prompt variant {name!r}. Available: {available}")
    return PROMPT_VARIANTS[name]


def build_prompt(
    question: str,
    variant: str = "strict_json",
    answer_type: str = "str",
) -> tuple[str, str]:
    """Build ``(system_prompt, user_prompt)`` for a benchmark question."""
    spec = get_prompt_variant(variant)
    if answer_type not in ANSWER_FORMAT_HINTS:
        available = ", ".join(sorted(ANSWER_FORMAT_HINTS))
        raise ValueError(f"Unknown answer_type {answer_type!r}. Available: {available}")

    format_hint = ANSWER_FORMAT_HINTS[answer_type]
    user_prompt = f"Question: {question.strip()}\nFormat requirement: {format_hint}"
    return spec.system_prompt, user_prompt
