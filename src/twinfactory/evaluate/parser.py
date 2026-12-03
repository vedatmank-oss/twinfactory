"""Deterministic parser for strict-JSON model outputs."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_EDGE_ARROW_RE = re.compile(r"\s*(?:<->|<--|-->|->|--|—|–|,)\s*|\s+-\s+")


class ParsedResponse(BaseModel):
    """Structured outcome of parsing raw model output."""

    raw_text: str
    parsed_ok: bool
    answer: Any = None
    confidence: float | None = None
    error: str | None = None


def _extract_balanced_json_objects(text: str) -> list[str]:
    """Scan text for balanced top-level ``{...}`` substrings."""
    objects: list[str] = []
    depth = 0
    start: int | None = None
    in_string = False
    escape = False

    for idx, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue

        if ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                objects.append(text[start : idx + 1])
                start = None

    return objects


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    """Extract the final JSON object from raw model text."""
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("empty_response")

    candidates: list[str] = [stripped]
    fenced = _CODE_FENCE_RE.findall(stripped)
    candidates.extend(reversed(fenced))
    candidates.extend(reversed(_extract_balanced_json_objects(stripped)))

    for candidate in candidates:
        try:
            loaded = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            return loaded

    raise ValueError("no_valid_json_object")


def _parse_confidence(value: Any) -> float | None:
    """Coerce confidence into ``[0.0, 1.0]`` or return ``None`` if absent/invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return None
    if not (0.0 <= conf <= 1.0):
        # Handle models that occasionally emit percentages like 85 instead of 0.85.
        if 1.0 < conf <= 100.0:
            conf = conf / 100.0
        else:
            return None
    return max(0.0, min(1.0, conf))


def normalize_bool(value: Any) -> bool:
    """Normalize booleans and common yes/no strings."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"true", "yes", "y", "1"}:
            return True
        if token in {"false", "no", "n", "0"}:
            return False
    raise ValueError(f"invalid_bool:{value!r}")


def normalize_int(value: Any) -> int:
    """Normalize integer values without silently truncating non-integers."""
    if isinstance(value, bool):
        raise ValueError(f"invalid_int:{value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise ValueError(f"non_integer_float:{value!r}")
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        try:
            return int(cleaned)
        except ValueError:
            as_float = float(cleaned)
            if as_float.is_integer():
                return int(as_float)
            raise ValueError(f"non_integer_string:{value!r}") from None
    raise ValueError(f"invalid_int:{value!r}")


def normalize_float(value: Any) -> float:
    """Normalize numeric values to float."""
    if isinstance(value, bool):
        raise ValueError(f"invalid_float:{value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return float(value.strip().replace(",", ""))
    raise ValueError(f"invalid_float:{value!r}")


def normalize_str(value: Any) -> str:
    """Normalize scalar answers to a whitespace-collapsed string."""
    if value is None or isinstance(value, (dict, list)):
        raise ValueError(f"invalid_str:{value!r}")
    return " ".join(str(value).strip().split())


def _parse_edge_item(item: Any) -> tuple[str, str]:
    """Parse a single edge representation into ``(u, v)``."""
    if isinstance(item, (list, tuple)) and len(item) == 2:
        return normalize_str(item[0]), normalize_str(item[1])
    if isinstance(item, dict):
        for u_key, v_key in (("u", "v"), ("source", "target"), ("from", "to")):
            if u_key in item and v_key in item:
                return normalize_str(item[u_key]), normalize_str(item[v_key])
    if isinstance(item, str):
        cleaned = item.strip().strip("()[]")
        parts = _EDGE_ARROW_RE.split(cleaned)
        if len(parts) == 2 and parts[0] and parts[1]:
            return normalize_str(parts[0]), normalize_str(parts[1])
    raise ValueError(f"invalid_edge_item:{item!r}")


def normalize_edge_list(value: Any) -> list[tuple[str, str]]:
    """Normalize a list of edge pairs from JSON or delimited strings."""
    if isinstance(value, str):
        raw_items = [part.strip() for part in value.split(";") if part.strip()]
        if len(raw_items) == 1 and "," in raw_items[0] and "-" in raw_items[0]:
            raw_items = [part.strip() for part in raw_items[0].split(",") if part.strip()]
        return [_parse_edge_item(item) for item in raw_items]
    if isinstance(value, list):
        return [_parse_edge_item(item) for item in value]
    raise ValueError(f"invalid_edge_list:{value!r}")


_NORMALIZERS = {
    "bool": normalize_bool,
    "int": normalize_int,
    "float": normalize_float,
    "str": normalize_str,
    "edge_list": normalize_edge_list,
}


def normalize_answer(value: Any, answer_type: str = "str") -> Any:
    """Normalize an extracted answer according to its declared type."""
    if answer_type not in _NORMALIZERS:
        available = ", ".join(sorted(_NORMALIZERS))
        raise ValueError(f"Unknown answer_type {answer_type!r}. Available: {available}")
    return _NORMALIZERS[answer_type](value)


def parse_response(raw_text: str, answer_type: str = "str") -> ParsedResponse:
    """Parse raw model text into a normalized answer and confidence."""
    try:
        payload = _extract_json_dict(raw_text)
    except ValueError as exc:
        return ParsedResponse(raw_text=raw_text, parsed_ok=False, error=str(exc))

    if "answer" not in payload:
        return ParsedResponse(
            raw_text=raw_text,
            parsed_ok=False,
            confidence=_parse_confidence(payload.get("confidence")),
            error="missing_answer_key",
        )

    confidence = _parse_confidence(payload.get("confidence"))
    try:
        normalized = normalize_answer(payload["answer"], answer_type=answer_type)
    except (TypeError, ValueError) as exc:
        return ParsedResponse(
            raw_text=raw_text,
            parsed_ok=False,
            confidence=confidence,
            error=f"answer_normalization_failed:{exc}",
        )

    return ParsedResponse(
        raw_text=raw_text,
        parsed_ok=True,
        answer=normalized,
        confidence=confidence,
    )
