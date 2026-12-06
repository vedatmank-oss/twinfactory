"""Strict reply parsing and answer normalisation (Task 5). No model is involved.

A reply is parsed only if it contains a JSON object with an "answer" key (the last such object
wins, so reasoning text before it is fine). There is no fuzzy fallback: a reply that is not in
the requested format is a format failure, reported separately from a wrong answer.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from twinfactory.tasks.probe import parse_edge_list

_DEC = json.JSONDecoder()


@dataclass
class ParsedReply:
    parse_ok: bool
    answer: Any = None
    confidence: float | None = None
    links: list | None = None


def extract_json_objects(text: str) -> list[dict]:
    out: list[dict] = []
    i = 0
    while True:
        i = text.find("{", i)
        if i == -1:
            return out
        try:
            obj, end = _DEC.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        if isinstance(obj, dict):
            out.append(obj)
        i = end


def _confidence(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if 1.0 < x <= 100.0:      # tolerate percentages
        x /= 100.0
    return x if 0.0 <= x <= 1.0 else None


def parse_reply(text: str) -> ParsedReply:
    objs = [o for o in extract_json_objects(text or "") if "answer" in o]
    if not objs:
        return ParsedReply(False)
    o = objs[-1]
    links = o.get("links")
    return ParsedReply(True, o["answer"], _confidence(o.get("confidence")),
                       links if isinstance(links, list) else None)


# ---- normalisation --------------------------------------------------------------------------
def _clean(s: str) -> str:
    return s.strip().strip("\"'`").strip().rstrip(".").strip()


def normalize_answer(raw: Any, answer_type: str) -> str | None:
    """Canonical string comparable with QAItem.answer, or None if the value is unusable."""
    if answer_type == "bool":
        if isinstance(raw, bool):
            return "yes" if raw else "no"
        if isinstance(raw, str):
            s = _clean(raw).casefold()
            if s in ("yes", "true"):
                return "yes"
            if s in ("no", "false"):
                return "no"
        return None

    if answer_type == "int":
        if isinstance(raw, bool):
            return None
        if isinstance(raw, int):
            return str(raw)
        if isinstance(raw, float):
            return str(int(raw)) if raw.is_integer() else None
        if isinstance(raw, str):
            s = _clean(raw)
            if re.fullmatch(r"-?\d+", s):
                return str(int(s))
            if re.fullmatch(r"-?\d+\.0+", s):
                return str(int(float(s)))
        return None

    if answer_type == "node":
        if isinstance(raw, list) and len(raw) == 1:
            raw = raw[0]
        if isinstance(raw, str):
            return _clean(raw) or None
        return None

    if answer_type == "node_list":
        if isinstance(raw, str):
            parts = re.split(r"[,;\n]", raw.strip().strip("[]"))
        elif isinstance(raw, list):
            parts = [x for x in raw if isinstance(x, (str, int)) and not isinstance(x, bool)]
        else:
            return None
        names = {_clean(str(p)) for p in parts}
        names.discard("")
        return ", ".join(sorted(names))

    if answer_type == "edge_list":
        if isinstance(raw, list):
            pairs = [(str(p[0]).strip(), str(p[1]).strip()) for p in raw
                     if isinstance(p, (list, tuple)) and len(p) == 2]
        elif isinstance(raw, str):
            pairs = parse_edge_list(raw)
        else:
            return None
        return json.dumps([list(p) for p in sorted(set(pairs))], ensure_ascii=False)

    raise ValueError(f"unknown answer_type {answer_type!r}")
