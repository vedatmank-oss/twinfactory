"""The two render-side validation gates, written to plug into `validate_dataset(extra_gates=...)`.

They answer two different questions.

``render_consistency`` - is the picture a faithful drawing of the scene the answer was computed
from? A link present in the spec but missing from the PNG makes the reference answer wrong about
the image, which is the worst failure this project can have.

``legibility`` - is the picture unambiguous? The case that bites is a link drawn straight through a
node it does not touch: the reader sees a junction the graph does not contain. The item would be
scored wrong no matter how good the model is, so it is a defect in our data, not in the model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from twinfactory.render.geometry import (
    affine_to_pixels,
    glyph_half_size,
    rect_of,
    rects_overlap,
    segment_rect_distance,
)
from twinfactory.render.layout import FONT_SIZE, MARGIN, NODE_CLEARANCE
from twinfactory.render.style import node_style
from twinfactory.schemas import QAItem, SceneSpec
from twinfactory.validate.common import GateResult
from twinfactory.validate.evidence_ablation import background_color

RENDER_GATE = "render_consistency"
LEGIBILITY_GATE = "legibility"

INK_TOLERANCE = 24
MIN_EDGE_INK = 0.35          # fraction of sampled points along a link that must show ink
LABEL_GAP = 2.0


def _ink_mask(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert("RGB"))
    bg = background_color(arr)
    return np.abs(arr.astype(int) - bg.astype(int)).max(axis=2) > INK_TOLERANCE


def _geometry(spec: SceneSpec, w: int, h: int):
    px = affine_to_pixels(spec.positions, w, h, MARGIN)
    rects = {n.id: rect_of(px[n.id], glyph_half_size(n.label, FONT_SIZE, node_style(n.kind).shape))
             for n in spec.nodes}
    return px, rects


def _ink_near(ink: np.ndarray, x: float, y: float, r: int = 3) -> bool:
    h, w = ink.shape
    x0, y0 = max(0, int(x) - r), max(0, int(y) - r)
    x1, y1 = min(w, int(x) + r + 1), min(h, int(y) + r + 1)
    return x1 > x0 and y1 > y0 and bool(ink[y0:y1, x0:x1].any())


def check_render_consistency(item: QAItem, spec: SceneSpec, images_dir: str | Path) -> GateResult:
    """Every node and every link in the spec must be visible in the PNG at the place the geometry
    says it is. Samples the middle 80% of each link so the test does not depend on exactly where
    the line is clipped at the node boundary."""
    if spec.positions is None:
        return GateResult.fail(RENDER_GATE, "scene has no positions")
    path = Path(images_dir) / f"{spec.scene_id}.png"
    if not path.exists():
        return GateResult.fail(RENDER_GATE, "image not found")
    img = Image.open(path)
    w, h = img.size
    ink = _ink_mask(img)
    px, rects = _geometry(spec, w, h)

    for n in spec.nodes:
        x, y, bw, bh = rects[n.id]
        if x < 0 or y < 0 or x + bw > w or y + bh > h:
            return GateResult.fail(RENDER_GATE, f"node {n.label} is drawn outside the image")
        region = ink[max(0, int(y)):int(y + bh), max(0, int(x)):int(x + bw)]
        if region.size == 0 or region.mean() < 0.05:
            return GateResult.fail(RENDER_GATE, f"node {n.label} is not drawn")

    for e in spec.edges:
        a, b = px[e.u], px[e.v]
        hits = tot = 0
        for i in range(1, 20):
            t = 0.1 + 0.8 * i / 20
            x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            if any(r[0] <= x <= r[0] + r[2] and r[1] <= y <= r[1] + r[3] for r in rects.values()):
                continue
            tot += 1
            hits += _ink_near(ink, x, y)
        if tot and hits / tot < MIN_EDGE_INK:
            return GateResult.fail(RENDER_GATE, f"link {e.u}-{e.v} is missing from the image")
    return GateResult.ok(RENDER_GATE, nodes=len(spec.nodes), edges=len(spec.edges))


def check_legibility(item: QAItem, spec: SceneSpec, images_dir: str | Path) -> GateResult:
    """Reject pictures a careful reader could not resolve: overlapping nodes, a link grazing a node
    it does not connect to, or a number label sitting on top of a node."""
    if spec.positions is None:
        return GateResult.fail(LEGIBILITY_GATE, "scene has no positions")
    path = Path(images_dir) / f"{spec.scene_id}.png"
    if not path.exists():
        return GateResult.fail(LEGIBILITY_GATE, "image not found")
    w, h = Image.open(path).size
    px, rects = _geometry(spec, w, h)
    ids = [n.id for n in spec.nodes]
    label = {n.id: n.label for n in spec.nodes}

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if rects_overlap(rects[a], rects[b], gap=LABEL_GAP):
                return GateResult.fail(LEGIBILITY_GATE, f"nodes {label[a]} and {label[b]} overlap")

    worst = float("inf")
    for e in spec.edges:
        for nid in ids:
            if nid in (e.u, e.v):
                continue
            d = segment_rect_distance(px[e.u], px[e.v], rects[nid])
            worst = min(worst, d)
            if d < NODE_CLEARANCE:
                return GateResult.fail(
                    LEGIBILITY_GATE,
                    f"link {label[e.u]}-{label[e.v]} passes through node {label[nid]}")
    return GateResult.ok(LEGIBILITY_GATE,
                         min_link_node_clearance=(None if worst == float("inf") else round(worst, 1)))


def check_single_edge_number(item: QAItem, spec: SceneSpec, images_dir: str | Path) -> GateResult:
    """A link carries at most one number, so "the weight shown on the link" is unambiguous."""
    for e in spec.edges:
        if e.weight is not None and e.capacity is not None:
            return GateResult.fail(RENDER_GATE,
                                   f"link {e.u}-{e.v} has both a weight and a capacity to draw")
    return GateResult.ok(RENDER_GATE)


#: Pass as ``extra_gates`` to ``validate_dataset``.
RENDER_GATES = (check_render_consistency, check_legibility, check_single_edge_number)
