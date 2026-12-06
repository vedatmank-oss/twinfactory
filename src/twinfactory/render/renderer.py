"""Draw a SceneSpec as a PNG and report where every node and link ended up.

Two contracts the rest of the pipeline depends on:

* Pixel geometry is an affine image of ``spec.positions``, so the crossings M1 computes from those
  coordinates are the crossings a reader sees.
* Every node and link gets a bounding box, keyed as ``schemas.edge_ref`` says (node id for a node,
  ``"u-v"`` for a link). The evidence-ablation gate paints those boxes out, so a box that is a few
  pixels off is a silently invalid item; the gate checks each box actually covers drawn ink.

The image is drawn at 2x and resampled down, because PIL does not antialias and jagged links are
harder to trace - a drawing artefact should never be the reason a model gets an item wrong.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

from twinfactory.render.geometry import (
    Point,
    Rect,
    affine_to_pixels,
    glyph_half_size,
    rect_of,
    union_rect,
)
from twinfactory.render.layout import (
    FONT_SIZE,
    MARGIN,
    best_positions,
    canvas_for,
    edge_label_rects,
)
from twinfactory.render.style import BACKGROUND, TEXT, edge_style, load_font, node_style
from twinfactory.schemas import EvidenceBox, QAItem, SceneSpec, edge_ref

SUPERSAMPLE = 2
MIN_BOX_THICKNESS = 16.0


@dataclass
class RenderResult:
    scene_id: str
    path: Path
    width: int
    height: int
    boxes: dict[str, Rect] = field(default_factory=dict)
    node_px: dict[str, Point] = field(default_factory=dict)
    node_rect: dict[str, Rect] = field(default_factory=dict)
    edge_label_rect: dict[str, Rect] = field(default_factory=dict)


# --------------------------------------------------------------------------------------- shapes
def _polygon_for(shape: str, cx: float, cy: float, hw: float, hh: float) -> list[Point] | None:
    if shape == "diamond":
        return [(cx, cy - hh), (cx + hw, cy), (cx, cy + hh), (cx - hw, cy)]
    if shape == "hex":
        k = hw * 0.42
        return [(cx - hw + k, cy - hh), (cx + hw - k, cy - hh), (cx + hw, cy),
                (cx + hw - k, cy + hh), (cx - hw + k, cy + hh), (cx - hw, cy)]
    return None


def _draw_node(d: ImageDraw.ImageDraw, kind: str, cx: float, cy: float, hw: float, hh: float, s: int) -> None:
    st = node_style(kind)
    box = [(cx - hw) * s, (cy - hh) * s, (cx + hw) * s, (cy + hh) * s]
    poly = _polygon_for(st.shape, cx * s, cy * s, hw * s, hh * s)
    if poly is not None:
        d.polygon(poly, fill=st.fill, outline=st.outline, width=2 * s)
    elif st.shape == "rect":
        d.rounded_rectangle(box, radius=6 * s, fill=st.fill, outline=st.outline, width=2 * s)
    else:
        d.ellipse(box, fill=st.fill, outline=st.outline, width=2 * s)


def _exit_point(start: Point, end: Point, rect: Rect) -> Point:
    """Walk from `start` (inside rect) towards `end` and return where the segment leaves the rect."""
    x, y, w, h = rect
    lo, hi = 0.0, 1.0
    for _ in range(24):
        mid = (lo + hi) / 2
        px = start[0] + (end[0] - start[0]) * mid
        py = start[1] + (end[1] - start[1]) * mid
        if x <= px <= x + w and y <= py <= y + h:
            lo = mid
        else:
            hi = mid
    return (start[0] + (end[0] - start[0]) * hi, start[1] + (end[1] - start[1]) * hi)


def _dashed(d: ImageDraw.ImageDraw, a: Point, b: Point, color, width: int, dash: tuple[int, int], s: int) -> None:
    on, off = dash[0] * s, dash[1] * s
    ax, ay, bx, by = a[0] * s, a[1] * s, b[0] * s, b[1] * s
    total = math.hypot(bx - ax, by - ay)
    if total == 0:
        return
    ux, uy = (bx - ax) / total, (by - ay) / total
    pos = 0.0
    while pos < total:
        seg = min(on, total - pos)
        d.line([(ax + ux * pos, ay + uy * pos), (ax + ux * (pos + seg), ay + uy * (pos + seg))],
               fill=color, width=width, joint="curve")
        pos += on + off


def _arrow_head(d: ImageDraw.ImageDraw, a: Point, b: Point, color, width: int, s: int) -> None:
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    size = (7 + 1.6 * width)
    for sign in (1, -1):
        th = ang + sign * math.radians(26)
        d.line([(b[0] * s, b[1] * s), ((b[0] - size * math.cos(th)) * s, (b[1] - size * math.sin(th)) * s)],
               fill=color, width=width, joint="curve")


def _edge_number(spec: SceneSpec, e) -> str | None:
    if e.weight is not None:
        return str(e.weight)
    if e.capacity is not None:
        return str(e.capacity)
    return None


# --------------------------------------------------------------------------------------- render
def render_scene(spec: SceneSpec, path: str | Path, *, canvas: tuple[int, int] | None = None,
                 margin: float = MARGIN, font_size: int = FONT_SIZE,
                 supersample: int = SUPERSAMPLE) -> RenderResult:
    if spec.positions is None:
        raise ValueError(f"scene {spec.scene_id} has no positions; run the layout stage first")
    W, H = canvas or canvas_for(len(spec.nodes))
    s = supersample
    px = affine_to_pixels(spec.positions, W, H, margin)
    halves = {n.id: glyph_half_size(n.label, font_size, node_style(n.kind).shape) for n in spec.nodes}
    rects = {n.id: rect_of(px[n.id], halves[n.id]) for n in spec.nodes}

    img = Image.new("RGB", (W * s, H * s), BACKGROUND)
    d = ImageDraw.Draw(img)
    font = load_font(font_size * s)
    small = load_font(max(10, font_size - 2) * s)

    boxes: dict[str, Rect] = {}
    label_rects: dict[str, Rect] = edge_label_rects(spec, px, rects)

    for e in spec.edges:
        st = edge_style(e.style)
        a = _exit_point(px[e.u], px[e.v], rects[e.u])
        b = _exit_point(px[e.v], px[e.u], rects[e.v])
        lw = max(1, st.width * s)
        if st.dash:
            _dashed(d, a, b, st.color, lw, st.dash, s)
        else:
            d.line([(a[0] * s, a[1] * s), (b[0] * s, b[1] * s)], fill=st.color, width=lw, joint="curve")
        if spec.directed:
            _arrow_head(d, a, b, st.color, lw, s)

        parts: list[Rect] = [(min(a[0], b[0]) - st.width - 3, min(a[1], b[1]) - st.width - 3,
                              abs(b[0] - a[0]) + 2 * st.width + 6, abs(b[1] - a[1]) + 2 * st.width + 6)]
        num = _edge_number(spec, e)
        if num is not None:
            lrect = label_rects[edge_ref(e.u, e.v)]
            lx, ly = lrect[0] + lrect[2] / 2, lrect[1] + lrect[3] / 2
            d.rounded_rectangle([lrect[0] * s, lrect[1] * s, (lrect[0] + lrect[2]) * s, (lrect[1] + lrect[3]) * s],
                                radius=4 * s, fill=BACKGROUND, outline=(170, 170, 170), width=max(1, s))
            d.text((lx * s, ly * s), num, font=small, fill=TEXT, anchor="mm")
            parts.append(lrect)

        bx = union_rect(parts)
        if bx[2] < MIN_BOX_THICKNESS:
            bx = (bx[0] - (MIN_BOX_THICKNESS - bx[2]) / 2, bx[1], MIN_BOX_THICKNESS, bx[3])
        if bx[3] < MIN_BOX_THICKNESS:
            bx = (bx[0], bx[1] - (MIN_BOX_THICKNESS - bx[3]) / 2, bx[2], MIN_BOX_THICKNESS)
        boxes[edge_ref(e.u, e.v)] = bx

    for n in spec.nodes:
        cx, cy = px[n.id]
        hw, hh = halves[n.id]
        _draw_node(d, n.kind, cx, cy, hw, hh, s)
        d.text((cx * s, cy * s), n.label, font=font, fill=TEXT, anchor="mm")
        boxes[n.id] = rects[n.id]

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.resize((W, H), Image.LANCZOS).save(out, format="PNG", optimize=True)
    return RenderResult(spec.scene_id, out, W, H, boxes, px, rects, label_rects)


def attach_boxes(item: QAItem, boxes: dict[str, Rect]) -> QAItem:
    """Copy the item with the evidence boxes its refs point at. Raises if a ref was never drawn,
    because a silently missing box would turn into an un-ablatable item."""
    out: list[EvidenceBox] = []
    for nid in item.evidence.nodes:
        if nid not in boxes:
            raise KeyError(f"{item.item_id}: no box for node {nid}")
        x, y, w, h = boxes[nid]
        out.append(EvidenceBox(ref=nid, x=x, y=y, w=w, h=h))
    for u, v in item.evidence.edges:
        key = edge_ref(u, v) if edge_ref(u, v) in boxes else edge_ref(v, u)
        if key not in boxes:
            raise KeyError(f"{item.item_id}: no box for link {u}-{v}")
        x, y, w, h = boxes[key]
        out.append(EvidenceBox(ref=edge_ref(u, v), x=x, y=y, w=w, h=h))
    return item.model_copy(update={"evidence_boxes": out})


def layout_and_render(spec: SceneSpec, images_dir: str | Path, **kw) -> tuple[SceneSpec, RenderResult]:
    """Give the scene positions if it has none, then draw it. Twins keep the positions they copied."""
    if spec.positions is None:
        pos, _, _ = best_positions(spec)
        spec = spec.model_copy(update={"positions": pos})
    res = render_scene(spec, Path(images_dir) / f"{spec.scene_id}.png", **kw)
    return spec, res


def render_all(scenes: Iterable[SceneSpec], images_dir: str | Path, **kw) -> dict[str, RenderResult]:
    return {sc.scene_id: layout_and_render(sc, images_dir, **kw)[1] for sc in scenes}
