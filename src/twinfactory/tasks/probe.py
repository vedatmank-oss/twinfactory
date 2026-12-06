"""Perception probe: "list every link you see", scored by set F1 against the true edge list.

Comparing probe F1 with final-answer correctness separates perception errors from reasoning
errors. Labels may contain '-', so pairs are exchanged as JSON, never as 'A-B' strings.
"""
from __future__ import annotations

import json
import re

from twinfactory.schemas import EvidenceRef, QAItem, SceneSpec
from twinfactory.tasks.programs import ANSWER_HINTS

PROBE_QUESTION = "List every link shown in the diagram as a pair of node labels."


def _norm_pair(a: str, b: str, directed: bool) -> tuple[str, str]:
    a, b = a.strip(), b.strip()
    return (a, b) if directed else tuple(sorted((a, b)))  # type: ignore[return-value]


def edge_list_gold(spec: SceneSpec) -> list[tuple[str, str]]:
    lab = spec.label_of()
    return sorted({_norm_pair(lab[e.u], lab[e.v], spec.directed) for e in spec.edges})


def make_probe_item(spec: SceneSpec) -> QAItem:
    gold = edge_list_gold(spec)
    return QAItem(
        item_id=f"{spec.scene_id}-probe",
        scene_id=spec.scene_id,
        level=1,
        task_type="edge_list",
        capability="perception_probe",
        question=PROBE_QUESTION + (" Each pair is [from, to], following the arrow." if spec.directed else ""),
        answer=json.dumps([list(p) for p in gold], ensure_ascii=False),
        answer_type="edge_list",
        params={},
        evidence=EvidenceRef(nodes=[n.id for n in spec.nodes], edges=[(e.u, e.v) for e in spec.edges]),
        meta={"answer_hint": ANSWER_HINTS["edge_list"], "directed": spec.directed, "n_gold": len(gold)},
    )


_PAIR_RE = re.compile(r"\[\s*[\"']?([^\"',\[\]]+?)[\"']?\s*,\s*[\"']?([^\"',\[\]]+?)[\"']?\s*\]")


def parse_edge_list(text: str) -> list[tuple[str, str]]:
    """Leniently parse a model reply into label pairs ([] if nothing usable)."""
    if not text:
        return []
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            pairs = [tuple(str(x) for x in p) for p in obj if isinstance(p, (list, tuple)) and len(p) == 2]
            if pairs or obj == []:
                return pairs  # type: ignore[return-value]
        except (json.JSONDecodeError, TypeError):
            pass
    return [(a, b) for a, b in _PAIR_RE.findall(text)]


def score_edge_list(pred_text: str, gold_json: str, directed: bool) -> dict[str, float | int]:
    gold = {_norm_pair(a, b, directed) for a, b in json.loads(gold_json)}
    pred = {_norm_pair(a, b, directed) for a, b in parse_edge_list(pred_text) if a.strip() != b.strip()}
    tp = len(gold & pred)
    precision = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    recall = tp / len(gold) if gold else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "n_pred": len(pred), "n_gold": len(gold),
        "hallucinated": len(pred - gold), "missed": len(gold - pred),
    }
