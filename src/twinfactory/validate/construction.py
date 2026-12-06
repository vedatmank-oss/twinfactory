"""Construction validity: is the item well-formed and consistent with its own scene? (cheap, first gate)"""
from __future__ import annotations

import json
import re

from twinfactory.schemas import QAItem, SceneSpec
from twinfactory.tasks.programs import PROGRAMS
from twinfactory.validate.common import GateResult

GATE = "construction"
POSITION_TASKS = {"edges_cross", "count_crossings"}


def check_item(item: QAItem, spec: SceneSpec | None) -> GateResult:
    if spec is None:
        return GateResult.fail(GATE, f"scene {item.scene_id!r} not found")
    if item.task_type not in PROGRAMS and item.task_type != "edge_list":
        return GateResult.fail(GATE, f"unknown task_type {item.task_type!r}")
    if item.task_type in PROGRAMS and PROGRAMS[item.task_type].answer_type != item.answer_type:
        return GateResult.fail(GATE, "answer_type does not match the program")
    ids = {n.id for n in spec.nodes}
    labels = {n.label for n in spec.nodes}
    q = item.question

    if not q.strip() or "{" in q or "}" in q:
        return GateResult.fail(GATE, "question is empty or has unfilled slots")
    if not item.meta.get("answer_hint"):
        return GateResult.fail(GATE, "answer_hint missing")

    for k, val in item.params.items():
        if isinstance(val, str):
            if val not in ids:
                return GateResult.fail(GATE, f"param {k}={val!r} is not a node of the scene")
            lab = spec.label_of()[val]
            if not re.search(rf"(?<![A-Za-z0-9\-]){re.escape(lab)}(?![A-Za-z0-9\-])", q):
                return GateResult.fail(GATE, f"question does not mention the label of param {k} ({lab})")

    for n in item.evidence.nodes:
        if n not in ids:
            return GateResult.fail(GATE, f"evidence node {n!r} not in scene")
    for u, v in item.evidence.edges:
        if spec.find_edge(u, v) is None:
            return GateResult.fail(GATE, f"evidence edge {u}-{v} not in scene")

    if item.task_type in POSITION_TASKS and spec.positions is None:
        return GateResult.fail(GATE, "crossing task on a scene without positions")

    a, t = item.answer, item.answer_type
    if t == "bool" and a not in ("yes", "no"):
        return GateResult.fail(GATE, f"bad bool answer {a!r}")
    if t == "int" and not re.fullmatch(r"\d+", a):
        return GateResult.fail(GATE, f"bad int answer {a!r}")
    if t == "node" and a not in labels:
        return GateResult.fail(GATE, f"answer {a!r} is not a node label")
    if t == "node_list":
        parts = a.split(", ")
        if not a or not set(parts) <= labels or parts != sorted(set(parts)):
            return GateResult.fail(GATE, "node_list answer is not a sorted set of labels")
    if t == "edge_list":
        try:
            pairs = json.loads(a)
            ok = all(isinstance(p, list) and len(p) == 2 and p[0] in labels and p[1] in labels for p in pairs)
        except (ValueError, TypeError):
            ok = False
        if not ok:
            return GateResult.fail(GATE, "edge_list answer is malformed")
    return GateResult.ok(GATE)
