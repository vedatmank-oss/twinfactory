"""Visual vocabulary for each skin: node shapes and colours by kind, edge appearance by style.

A skin changes only how the picture LOOKS. It never changes the graph, so the reference answer
for a scene is identical under every skin. That is what makes the skin a difficulty knob we can
turn without touching correctness.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

Color = tuple[int, int, int]

BACKGROUND: Color = (255, 255, 255)
TEXT: Color = (17, 17, 17)
OUTLINE: Color = (40, 40, 40)


@dataclass(frozen=True)
class NodeStyle:
    shape: str          # "circle" | "rect" | "diamond" | "hex"
    fill: Color
    outline: Color = OUTLINE


@dataclass(frozen=True)
class EdgeStyle:
    color: Color
    width: int
    dash: tuple[int, int] | None = None   # (on, off) in pixels; None = solid


_GREY = NodeStyle("circle", (222, 226, 232))

NODE_STYLES: dict[str, NodeStyle] = {
    "node": _GREY,
    # power_grid
    "substation": NodeStyle("rect", (205, 224, 243)),
    "generator": NodeStyle("circle", (250, 222, 186)),
    "load": NodeStyle("diamond", (214, 238, 214)),
    # it_topology
    "router": NodeStyle("diamond", (214, 227, 247)),
    "switch": NodeStyle("rect", (228, 222, 243)),
    "server": NodeStyle("hex", (233, 233, 233)),
    # supply_chain
    "supplier": NodeStyle("circle", (248, 226, 205)),
    "factory": NodeStyle("rect", (222, 231, 243)),
    "warehouse": NodeStyle("hex", (229, 240, 221)),
    "store": NodeStyle("diamond", (245, 219, 226)),
}

EDGE_STYLES: dict[str, EdgeStyle] = {
    "solid": EdgeStyle((60, 60, 60), 3),
    # power_grid: high voltage is heavier than low voltage
    "hv": EdgeStyle((40, 40, 40), 5),
    "lv": EdgeStyle((110, 110, 110), 3),
    # it_topology
    "fiber": EdgeStyle((30, 90, 150), 4),
    "copper": EdgeStyle((150, 100, 40), 3, dash=(11, 7)),
    # supply_chain
    "road": EdgeStyle((70, 70, 70), 3),
    "rail": EdgeStyle((60, 60, 60), 4, dash=(14, 8)),
    "sea": EdgeStyle((40, 110, 160), 3, dash=(4, 7)),
}


def node_style(kind: str) -> NodeStyle:
    return NODE_STYLES.get(kind, _GREY)


def edge_style(style: str) -> EdgeStyle:
    return EDGE_STYLES.get(style, EDGE_STYLES["solid"])


_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


@lru_cache(maxsize=16)
def load_font(size: int) -> ImageFont.FreeTypeFont:
    """A real TrueType face at a known size. Falls back to the copy matplotlib ships, which is
    present wherever our own dependencies are, so rendering never silently drops to a bitmap font
    that the legibility gate cannot measure."""
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    try:
        import matplotlib
        p = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
        if p.exists():
            return ImageFont.truetype(str(p), size)
    except Exception:  # pragma: no cover - only if matplotlib is absent
        pass
    raise RuntimeError("no TrueType font available; install fonts-dejavu or matplotlib")
