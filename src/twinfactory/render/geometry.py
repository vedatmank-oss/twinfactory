"""Pure geometry shared by the layout scorer, the renderer and the render gates.

All of it works in pixel space. The map from scene coordinates to pixels is affine, which matters:
an affine map sends straight lines to straight lines and preserves which pairs of segments cross,
so the crossing tasks M1 computes from `spec.positions` stay true of the drawn picture.
"""
from __future__ import annotations

import math

from twinfactory.render.style import load_font

Point = tuple[float, float]
Rect = tuple[float, float, float, float]   # x, y, w, h


# A shape holds less than its bounding box, so the text has to be given room: a diamond with
# half-diagonals (hw, hh) only contains a rectangle of half-size (hw/2, hh/2). Without this the
# label spills out of the shape and the picture looks broken.
SHAPE_ROOM: dict[str, float] = {"rect": 1.0, "hex": 1.14, "circle": 1.30, "diamond": 1.75}


def glyph_half_size(label: str, font_size: int, shape: str = "rect",
                    pad_x: int = 10, pad_y: int = 6) -> tuple[float, float]:
    """Half width and half height of the shape drawn around `label`, including padding."""
    font = load_font(font_size)
    x0, y0, x1, y1 = font.getbbox(label or "x")
    room = SHAPE_ROOM.get(shape, 1.0)
    hw = ((x1 - x0) / 2 + pad_x) * room
    hh = ((y1 - y0) / 2 + pad_y) * room
    r = max(hh, 13.0)
    return (max(hw, r), r)


def rect_of(center: Point, half: tuple[float, float]) -> Rect:
    return (center[0] - half[0], center[1] - half[1], 2 * half[0], 2 * half[1])


def rects_overlap(a: Rect, b: Rect, gap: float = 0.0) -> bool:
    return not (a[0] + a[2] + gap <= b[0] or b[0] + b[2] + gap <= a[0]
                or a[1] + a[3] + gap <= b[1] or b[1] + b[3] + gap <= a[1])


def union_rect(rects: list[Rect]) -> Rect:
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[0] + r[2] for r in rects)
    y1 = max(r[1] + r[3] for r in rects)
    return (x0, y0, x1 - x0, y1 - y0)


def point_segment_distance(p: Point, a: Point, b: Point) -> float:
    px, py = p
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    den = dx * dx + dy * dy
    if den == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / den))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def segment_rect_distance(a: Point, b: Point, rect: Rect, samples: int = 24) -> float:
    """Smallest distance from the segment to the rectangle (0 when it enters the rectangle)."""
    x, y, w, h = rect
    best = float("inf")
    for i in range(samples + 1):
        t = i / samples
        px, py = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        dx = max(x - px, 0.0, px - (x + w))
        dy = max(y - py, 0.0, py - (y + h))
        best = min(best, math.hypot(dx, dy))
        if best == 0.0:
            break
    return best


def _orient(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    """Proper crossing: the two open segments meet at exactly one interior point."""
    d1, d2 = _orient(c, d, a), _orient(c, d, b)
    d3, d4 = _orient(a, b, c), _orient(a, b, d)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def crossing_angle(a: Point, b: Point, c: Point, d: Point) -> float:
    """Angle between two segments in degrees, folded into [0, 90]."""
    v1 = (b[0] - a[0], b[1] - a[1])
    v2 = (d[0] - c[0], d[1] - c[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return 90.0
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    ang = math.degrees(math.acos(abs(cos)))
    return ang


def affine_to_pixels(positions: dict[str, Point], width: int, height: int,
                     margin: float) -> dict[str, Point]:
    """Fit the point cloud into the canvas with a single uniform scale (aspect preserved) and
    centre it. Uniform scale keeps angles, so a crossing looks like a crossing."""
    xs = [p[0] for p in positions.values()]
    ys = [p[1] for p in positions.values()]
    spanx = (max(xs) - min(xs)) or 1.0
    spany = (max(ys) - min(ys)) or 1.0
    s = min((width - 2 * margin) / spanx, (height - 2 * margin) / spany)
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return {k: (width / 2 + (x - cx) * s, height / 2 + (y - cy) * s) for k, (x, y) in positions.items()}


def point_segment_distances(points, ax: float, ay: float, bx: float, by: float):
    """Vectorised distance from many points to one segment. Used by the layout search, which
    evaluates every (node, link) pair on every iteration; the per-pair Python version is too slow
    once a scene has 25 nodes and 40 links."""
    import numpy as np

    p = np.asarray(points, dtype=float)
    d = np.array([bx - ax, by - ay], dtype=float)
    den = float(d @ d)
    if den == 0.0:
        return np.hypot(p[:, 0] - ax, p[:, 1] - ay)
    t = np.clip(((p[:, 0] - ax) * d[0] + (p[:, 1] - ay) * d[1]) / den, 0.0, 1.0)
    return np.hypot(p[:, 0] - (ax + t * d[0]), p[:, 1] - (ay + t * d[1]))


def edge_label_box(a: Point, b: Point, text: str, font_size: int, offset: float = 12.0,
                   t: float = 0.5, side: float = 1.0) -> Rect:
    """Where a link's number sits: at fraction `t` along the link, pushed `offset` pixels to one
    side of it. Defined here so the layout scorer, the renderer and the gates all predict the same
    rectangle."""
    font = load_font(max(10, font_size - 2))
    x0, y0, x1, y1 = font.getbbox(text)
    hw, hh = (x1 - x0) / 2 + 5, (y1 - y0) / 2 + 4
    mx, my = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy) or 1.0
    return (mx - dy / n * offset * side - hw, my + dx / n * offset * side - hh, 2 * hw, 2 * hh)
