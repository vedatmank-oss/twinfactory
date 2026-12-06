"""Exact-match grading (Task 5). The grading path never calls a model."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from twinfactory.evaluate.parser import ParsedReply, normalize_answer
from twinfactory.schemas import QAItem, SceneSpec
from twinfactory.tasks.probe import edge_list_gold, score_edge_list


@dataclass
class Grade:
    parsed: str | None
    correct: bool
    format_ok: bool
    metrics: dict = field(default_factory=dict)


def _split(s: str) -> set[str]:
    return {p.strip().casefold() for p in s.split(",") if p.strip()}


def grade(item: QAItem, reply: ParsedReply | None, scene: SceneSpec | None = None) -> Grade:
    """Compare a parsed reply with the item's gold answer.

    * bool / int      exact string match after normalisation
    * node            case-insensitive label match
    * node_list       set equality (order-free, case-insensitive)
    * edge_list       exact set of links (probe F1 etc. in metrics)
    If the reply carries "links" (the enumerate variant) and the scene is known, perception
    metrics links_* are added for every item type.
    """
    if reply is None or not reply.parse_ok:
        return Grade(None, False, False)

    metrics: dict = {}
    if reply.links is not None and scene is not None:
        directed = scene.directed
        gold = json.dumps([list(p) for p in edge_list_gold(scene)], ensure_ascii=False)
        sc = score_edge_list(json.dumps(reply.links), gold, directed)
        metrics.update({f"links_{k}": v for k, v in sc.items()})

    norm = normalize_answer(reply.answer, item.answer_type)
    if norm is None:
        return Grade(None, False, False, metrics)

    t = item.answer_type
    if t in ("bool", "int"):
        ok = norm == item.answer
    elif t == "node":
        ok = norm.casefold() == item.answer.casefold()
    elif t == "node_list":
        ok = _split(norm) == _split(item.answer)
    elif t == "edge_list":
        sc = score_edge_list(norm, item.answer, bool(item.meta.get("directed", False)))
        metrics.update({k: v for k, v in sc.items()})
        ok = sc["f1"] == 1.0
    else:  # pragma: no cover
        raise ValueError(t)
    return Grade(norm, ok, True, metrics)
