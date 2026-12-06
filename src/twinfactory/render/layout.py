"""Node placement, and the search that makes a placement legible.

Why this is not just `nx.spring_layout`: a layout can be geometrically fine and still make the
picture *wrong to read*. The case that matters is an edge drawn straight through a node it is not
connected to. A reader - human or model - sees a junction that the reference answer says does not
exist, so the item is unanswerable from the image however good the model is. We therefore score
candidate layouts for legibility and keep the best one, and the render gates re-check the result.

Positions are produced once per base scene and copied by its twin, so a twin image differs from its
base only by the edited link.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable

import networkx as nx

import numpy as np

from twinfactory.render.geometry import (
    Point,
    affine_to_pixels,
    crossing_angle,
    edge_label_box,
    glyph_half_size,
    point_segment_distances,
    rect_of,
    rects_overlap,
    segments_cross,
)
from twinfactory.render.style import node_style
from twinfactory.schemas import SceneSpec

CANVAS = (940, 700)
MARGIN = 64
FONT_SIZE = 15

LAYOUTS = ("spring", "kamada_kawai", "circular", "shell", "spiral")

# A link must clear any node it does not touch by this many pixels, or the junction is ambiguous.
NODE_CLEARANCE = 9.0
# Two links meeting at less than this angle overlap visually instead of crossing cleanly.
MIN_CROSS_ANGLE = 18.0


@dataclass
class LayoutScore:
    penalty: float
    node_overlaps: int = 0
    edge_through_node: int = 0
    shallow_crossings: int = 0
    label_collisions: int = 0
    out_of_frame: int = 0
    min_node_gap: float = 0.0
    problems: list[str] = field(default_factory=list)

    @property
    def is_legible(self) -> bool:
        return (self.node_overlaps == 0 and self.edge_through_node == 0
                and self.out_of_frame == 0 and self.label_collisions == 0)


def raw_layout(spec: SceneSpec, name: str, seed: int) -> dict[str, Point]:
    """One candidate placement in arbitrary coordinates."""
    G = spec.to_networkx()
    H = G.to_undirected() if spec.directed else G
    rng = random.Random(seed)
    if name == "spring":
        pos = nx.spring_layout(H, seed=seed, k=1.25 / math.sqrt(max(1, H.number_of_nodes())), iterations=160)
    elif name == "kamada_kawai":
        init = nx.random_layout(H, seed=seed)
        try:
            pos = nx.kamada_kawai_layout(H, pos=init)
        except Exception:
            pos = nx.spring_layout(H, seed=seed, iterations=160)
    elif name == "circular":
        order = list(H.nodes())
        rng.shuffle(order)
        n = max(1, len(order))
        pos = {nid: (math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n))
               for i, nid in enumerate(order)}
    elif name == "shell":
        nodes = sorted(H.nodes(), key=lambda n: -H.degree(n))
        rng.shuffle(nodes)
        k = max(1, len(nodes) // 3)
        shells = [nodes[:k], nodes[k:]] if len(nodes) > k else [nodes]
        pos = nx.shell_layout(H, nlist=[s for s in shells if s])
    elif name == "spiral":
        pos = nx.spiral_layout(H, resolution=0.5 + rng.random())
    else:
        raise ValueError(f"unknown layout {name}")
    return {k: (float(v[0]), float(v[1])) for k, v in pos.items()}


def edge_number(e) -> str | None:
    """The single number drawn on a link, if any (weight, else capacity)."""
    if e.weight is not None:
        return str(e.weight)
    if e.capacity is not None:
        return str(e.capacity)
    return None


#: Positions a number label may take, in order of preference: (fraction along the link, side).
LABEL_SLOTS = ((0.5, 1.0), (0.5, -1.0), (0.34, 1.0), (0.66, 1.0), (0.34, -1.0), (0.66, -1.0),
               (0.24, 1.0), (0.76, -1.0))


def edge_label_rects(spec: SceneSpec, px: dict[str, Point],
                     node_rects: dict[str, tuple] | None = None) -> dict[str, tuple]:
    """Choose where every link's number goes, avoiding the nodes and the labels already placed.

    A number parked on top of another link or another number is not a cosmetic problem: the reader
    cannot tell which link it belongs to, so "the weight shown on the link" has no single answer.
    Slots are tried in a fixed order, so the choice is deterministic and the gates can reproduce it.
    """
    rects = node_rects if node_rects is not None else _glyphs(spec, px)
    placed: dict[str, tuple] = {}
    for e in spec.edges:
        num = edge_number(e)
        if num is None:
            continue
        a, b = px[e.u], px[e.v]
        chosen = None
        for t, side in LABEL_SLOTS:
            box = edge_label_box(a, b, num, FONT_SIZE, t=t, side=side)
            if any(rects_overlap(box, r, gap=1.0) for r in rects.values()):
                continue
            if any(rects_overlap(box, r, gap=1.0) for r in placed.values()):
                continue
            chosen = box
            break
        placed[f"{e.u}-{e.v}"] = chosen if chosen is not None else edge_label_box(a, b, num, FONT_SIZE)
    return placed


def _glyphs(spec: SceneSpec, px: dict[str, Point]) -> dict[str, tuple]:
    return {n.id: rect_of(px[n.id], glyph_half_size(n.label, FONT_SIZE, node_style(n.kind).shape))
            for n in spec.nodes}


def score_layout(spec: SceneSpec, positions: dict[str, Point], canvas: tuple[int, int] = CANVAS,
                 margin: float = MARGIN) -> LayoutScore:
    """Legibility penalty for a placement. Lower is better; 0 means nothing is ambiguous."""
    w, h = canvas
    px = affine_to_pixels(positions, w, h, margin)
    rects = _glyphs(spec, px)
    sc = LayoutScore(penalty=0.0, min_node_gap=float("inf"))
    ids = [n.id for n in spec.nodes]

    for i, a in enumerate(ids):
        ra = rects[a]
        if ra[0] < 2 or ra[1] < 2 or ra[0] + ra[2] > w - 2 or ra[1] + ra[3] > h - 2:
            sc.out_of_frame += 1
            sc.problems.append(f"node {a} leaves the canvas")
        for b in ids[i + 1:]:
            gap = math.hypot(px[a][0] - px[b][0], px[a][1] - px[b][1])
            sc.min_node_gap = min(sc.min_node_gap, gap)
            if rects_overlap(ra, rects[b], gap=6.0):
                sc.node_overlaps += 1
                sc.problems.append(f"nodes {a} and {b} overlap")

    segs = [(e.u, e.v, px[e.u], px[e.v]) for e in spec.edges]
    centres = np.array([px[i] for i in ids], dtype=float)
    radius = np.array([math.hypot(rects[i][2], rects[i][3]) / 2 for i in ids], dtype=float)
    index = {nid: i for i, nid in enumerate(ids)}
    for u, v, a, b in segs:
        clear = point_segment_distances(centres, a[0], a[1], b[0], b[1]) - radius
        clear[index[u]] = clear[index[v]] = np.inf
        for j in np.nonzero(clear < NODE_CLEARANCE)[0]:
            sc.edge_through_node += 1
            sc.problems.append(f"link {u}-{v} passes through node {ids[j]}")

    for i, (u1, v1, a1, b1) in enumerate(segs):
        for u2, v2, a2, b2 in segs[i + 1:]:
            if {u1, v1} & {u2, v2}:
                continue
            if segments_cross(a1, b1, a2, b2) and crossing_angle(a1, b1, a2, b2) < MIN_CROSS_ANGLE:
                sc.shallow_crossings += 1

    labels = edge_label_rects(spec, px, rects)
    keys = list(labels)
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1:]:
            if rects_overlap(labels[k1], labels[k2], gap=1.0):
                sc.label_collisions += 1
        for nid in ids:
            if rects_overlap(labels[k1], rects[nid], gap=1.0):
                sc.label_collisions += 1

    if sc.min_node_gap == float("inf"):
        sc.min_node_gap = 0.0
    sc.penalty = (1000 * sc.out_of_frame + 400 * sc.edge_through_node + 300 * sc.node_overlaps
                  + 25 * sc.shallow_crossings + 120 * sc.label_collisions
                  + max(0.0, 70.0 - sc.min_node_gap))
    return sc


def canvas_for(n_nodes: int) -> tuple[int, int]:
    """Bigger graphs get a bigger sheet of paper. A fixed canvas makes a 25-node diagram a thicket
    no layout can save, and shrinking the nodes instead would just make the labels unreadable.
    Capped, because every extra pixel is money: a vision model is billed by image area."""
    s = min(1.36, max(1.0, (n_nodes / 11) ** 0.5))
    return (int(CANVAS[0] * s), int(CANVAS[1] * s))


def repair_positions(spec: SceneSpec, positions: dict[str, Point], canvas: tuple[int, int],
                     margin: float = MARGIN, iters: int = 90) -> dict[str, Point]:
    """Nudge nodes out of the way of links they do not belong to, and apart from each other.

    The force-directed layouts optimise edge length, not readability, so they happily park a node
    on top of an unrelated link. This is a short relaxation afterwards that pushes only in the two
    directions that matter. Returned coordinates are pixels; the renderer re-fits them, so working
    in pixel space here is safe.
    """
    w, h = canvas
    px = dict(affine_to_pixels(positions, w, h, margin))
    halves = {n.id: glyph_half_size(n.label, FONT_SIZE, node_style(n.kind).shape) for n in spec.nodes}
    ids = [n.id for n in spec.nodes]
    index = {nid: i for i, nid in enumerate(ids)}
    radius = np.array([math.hypot(*halves[i]) for i in ids], dtype=float)

    for step in range(iters):
        damp = 1.0 - step / (iters + 1)
        disp = {i: [0.0, 0.0] for i in ids}
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                dx, dy = px[b][0] - px[a][0], px[b][1] - px[a][1]
                dist = math.hypot(dx, dy) or 0.01
                need = (halves[a][0] + halves[b][0]) * 0.85 + 18
                if dist < need:
                    f = (need - dist) / dist * 0.5
                    disp[a][0] -= dx * f; disp[a][1] -= dy * f
                    disp[b][0] += dx * f; disp[b][1] += dy * f
        centres = np.array([px[i] for i in ids], dtype=float)
        want = NODE_CLEARANCE + 14
        for e in spec.edges:
            a, b = px[e.u], px[e.v]
            clear = point_segment_distances(centres, a[0], a[1], b[0], b[1]) - radius
            clear[index[e.u]] = clear[index[e.v]] = np.inf
            hits = np.nonzero(clear < want)[0]
            if hits.size == 0:
                continue
            ex, ey = b[0] - a[0], b[1] - a[1]
            n = math.hypot(ex, ey) or 0.01
            nx_, ny_ = -ey / n, ex / n
            for j in hits:
                nid = ids[j]
                side = 1.0 if ((px[nid][0] - a[0]) * nx_ + (px[nid][1] - a[1]) * ny_) >= 0 else -1.0
                push = (want - float(clear[j])) * 0.8
                disp[nid][0] += nx_ * side * push
                disp[nid][1] += ny_ * side * push
                for end in (e.u, e.v):
                    disp[end][0] -= nx_ * side * push * 0.15
                    disp[end][1] -= ny_ * side * push * 0.15
        moved = 0.0
        for i in ids:
            dx, dy = disp[i][0] * damp, disp[i][1] * damp
            m = math.hypot(dx, dy)
            if m > 26:
                dx, dy = dx / m * 26, dy / m * 26
            hw, hh = halves[i]
            nx2 = min(w - margin / 2 - hw, max(margin / 2 + hw, px[i][0] + dx))
            ny2 = min(h - margin / 2 - hh, max(margin / 2 + hh, px[i][1] + dy))
            moved += abs(nx2 - px[i][0]) + abs(ny2 - px[i][1])
            px[i] = (nx2, ny2)
        if moved < 0.5:
            break
    return px


def best_positions(spec: SceneSpec, attempts: int = 8, canvas: tuple[int, int] | None = None,
                   margin: float = MARGIN, allow_other_layouts: bool = True
                   ) -> tuple[dict[str, Point], LayoutScore, str]:
    """Search placements and return the most legible one.

    The layout family the scene asks for is tried first, across several seeds. Only if none of
    those is legible do we fall back to other families, so the layout knob keeps its meaning while
    the picture stays readable. Deterministic: seeds derive from the scene's own seed.
    """
    canvas = canvas or canvas_for(len(spec.nodes))
    # Dense scenes have far fewer legible placements, so they get a longer search. Spending a
    # second here is much cheaper than throwing the scene away at the legibility gate.
    if len(spec.nodes) > 20 or len(spec.edges) > 34:
        attempts = max(attempts, 18)
    repairs = 6 if len(spec.nodes) > 20 else 3
    families = [spec.layout if spec.layout in LAYOUTS else "spring"]
    if allow_other_layouts:
        families += [f for f in LAYOUTS if f != families[0]]
    best: tuple[dict, LayoutScore, str] | None = None

    def consider(pos, fam):
        nonlocal best
        sc = score_layout(spec, pos, canvas, margin)
        if best is None or sc.penalty < best[1].penalty:
            best = (pos, sc, fam)
        return sc

    for fam in families:
        candidates = []
        for i in range(attempts):
            try:
                raw = raw_layout(spec, fam, seed=spec.seed * 1009 + i * 17 + 3)
            except Exception:
                continue
            sc = consider(raw, fam)
            if sc.is_legible and sc.penalty < 40:
                return best
            candidates.append((sc.penalty, i, raw))
        # repair is the expensive step, so only the most promising placements get it
        for _, _, raw in sorted(candidates, key=lambda c: c[0])[:repairs]:
            sc = consider(repair_positions(spec, raw, canvas, margin), fam)
            if sc.is_legible and sc.penalty < 40:
                return best
        if best is not None and best[1].is_legible:
            return best
    assert best is not None
    return best


def make_positions_fn(attempts: int = 8, canvas: tuple[int, int] | None = None,
                      margin: float = MARGIN) -> Callable[[SceneSpec], dict[str, Point]]:
    """A `positions_fn` for M1's generate_dataset: scene -> positions, chosen for legibility."""
    def fn(spec: SceneSpec) -> dict[str, Point]:
        pos, _, _ = best_positions(spec, attempts=attempts, canvas=canvas, margin=margin)
        return pos
    return fn
