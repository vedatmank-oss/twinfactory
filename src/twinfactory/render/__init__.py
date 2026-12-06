"""Scene -> PNG: layout, drawing, evidence boxes and the render-side validation gates."""
from twinfactory.render.gates import RENDER_GATES, check_legibility, check_render_consistency
from twinfactory.render.layout import best_positions, make_positions_fn, score_layout
from twinfactory.render.renderer import (
    RenderResult,
    attach_boxes,
    layout_and_render,
    render_all,
    render_scene,
)

__all__ = ["RENDER_GATES", "RenderResult", "attach_boxes", "best_positions", "check_legibility",
           "check_render_consistency", "layout_and_render", "make_positions_fn", "render_all",
           "render_scene", "score_layout"]
