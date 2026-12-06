"""Minimal stand-in for M2's renderer: draws a scene with PIL and returns evidence boxes.

Only for tests. Node boxes use the node id as ref; edge boxes use 'u-v' (schemas.edge_ref).
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from twinfactory.schemas import EvidenceBox, QAItem, SceneSpec, edge_ref

SIZE, MARGIN, R = 600, 50, 12


def _px(spec: SceneSpec):
    xs = [p[0] for p in spec.positions.values()]
    ys = [p[1] for p in spec.positions.values()]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    sx = (SIZE - 2 * MARGIN) / (x1 - x0 or 1)
    sy = (SIZE - 2 * MARGIN) / (y1 - y0 or 1)
    return {k: (MARGIN + (x - x0) * sx, MARGIN + (y - y0) * sy) for k, (x, y) in spec.positions.items()}


def render(spec: SceneSpec, path: Path) -> dict[str, tuple[float, float, float, float]]:
    pts = _px(spec)
    img = Image.new("RGB", (SIZE, SIZE), "white")
    d = ImageDraw.Draw(img)
    boxes = {}
    for e in spec.edges:
        a, b = pts[e.u], pts[e.v]
        d.line([a, b], fill="black", width=3)
        x0, y0, x1, y1 = min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])
        boxes[edge_ref(e.u, e.v)] = (x0 - 3, y0 - 3, x1 - x0 + 6, y1 - y0 + 6)
    for n in spec.nodes:
        x, y = pts[n.id]
        d.ellipse([x - R, y - R, x + R, y + R], fill="#3366cc", outline="black")
        boxes[n.id] = (x - R, y - R, 2 * R, 2 * R)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return boxes


def attach_boxes(item: QAItem, boxes: dict[str, tuple[float, float, float, float]]) -> QAItem:
    out = []
    for n in item.evidence.nodes:
        out.append(EvidenceBox(ref=n, x=boxes[n][0], y=boxes[n][1], w=boxes[n][2], h=boxes[n][3]))
    for u, v in item.evidence.edges:
        key = edge_ref(u, v) if edge_ref(u, v) in boxes else edge_ref(v, u)
        b = boxes[key]
        out.append(EvidenceBox(ref=edge_ref(u, v), x=b[0], y=b[1], w=b[2], h=b[3]))
    return item.model_copy(update={"evidence_boxes": out})
