import math

import numpy as np
import pytest
from PIL import Image

from twinfactory.render.gates import (
    check_legibility,
    check_render_consistency,
    check_single_edge_number,
)
from twinfactory.render.geometry import (
    affine_to_pixels,
    crossing_angle,
    point_segment_distance,
    point_segment_distances,
    segment_rect_distance,
    segments_cross,
)
from twinfactory.render.layout import (
    best_positions,
    canvas_for,
    edge_label_rects,
    raw_layout,
    repair_positions,
    score_layout,
)
from twinfactory.render.renderer import attach_boxes, render_scene
from twinfactory.scene.generator import generate, load_gen_config
from twinfactory.schemas import EdgeSpec, EvidenceRef, NodeSpec, QAItem, SceneSpec
from twinfactory.validate.evidence_ablation import background_color
from twinfactory.validate.evidence_ablation import check_item as ablation_check


def _scene(positions=None, **kw):
    nodes = [NodeSpec(id=f"n{i}", label=f"N{i}") for i in range(4)]
    edges = [EdgeSpec(u="n0", v="n1"), EdgeSpec(u="n1", v="n2"), EdgeSpec(u="n2", v="n3")]
    return SceneSpec(scene_id="s1", seed=1, nodes=nodes, edges=edges,
                     positions=positions or {"n0": (0, 0), "n1": (1, 0), "n2": (1, 1), "n3": (0, 1)}, **kw)


# ------------------------------------------------------------------------------------ geometry
def test_point_segment_distance_endpoints_and_middle():
    assert point_segment_distance((0, 1), (0, 0), (10, 0)) == pytest.approx(1)
    assert point_segment_distance((-5, 0), (0, 0), (10, 0)) == pytest.approx(5)
    assert point_segment_distance((5, 3), (0, 0), (10, 0)) == pytest.approx(3)


def test_vectorised_distance_matches_scalar():
    pts = [(0, 1), (-5, 0), (5, 3), (12, -4)]
    got = point_segment_distances(pts, 0, 0, 10, 0)
    want = [point_segment_distance(p, (0, 0), (10, 0)) for p in pts]
    assert np.allclose(got, want)


def test_segments_cross_and_angle():
    assert segments_cross((0, 0), (10, 10), (0, 10), (10, 0))
    assert not segments_cross((0, 0), (1, 1), (5, 5), (6, 6))
    assert crossing_angle((0, 0), (10, 0), (0, 0), (0, 10)) == pytest.approx(90)
    assert crossing_angle((0, 0), (10, 0), (0, 1), (10, 1.2)) < 5


def test_segment_rect_distance_zero_when_it_enters():
    assert segment_rect_distance((0, 5), (10, 5), (4, 4, 2, 2)) == 0.0
    assert segment_rect_distance((0, 0), (10, 0), (4, 4, 2, 2)) == pytest.approx(4, abs=0.5)


def test_affine_preserves_which_segments_cross():
    """The crossing questions are computed from scene coordinates but answered from the picture,
    so the scene -> pixel map must not create or destroy a single crossing."""
    cfg = load_gen_config("medium")
    for seed in range(12):
        sc = generate(cfg, seed=seed)
        pos, _, _ = best_positions(sc, attempts=2)
        px = affine_to_pixels(pos, 940, 700, 64)
        for i, e1 in enumerate(sc.edges):
            for e2 in sc.edges[i + 1:]:
                if {e1.u, e1.v} & {e2.u, e2.v}:
                    continue
                a = segments_cross(pos[e1.u], pos[e1.v], pos[e2.u], pos[e2.v])
                b = segments_cross(px[e1.u], px[e1.v], px[e2.u], px[e2.v])
                assert a == b, f"crossing changed for {e1.u}-{e1.v} / {e2.u}-{e2.v}"


# -------------------------------------------------------------------------------------- layout
def test_score_flags_a_link_drawn_through_a_node():
    """n0 - n2 passes straight over n1, which looks like a junction that the graph does not have."""
    sc = SceneSpec(scene_id="s", seed=1,
                   nodes=[NodeSpec(id=f"n{i}", label=f"N{i}") for i in range(3)],
                   edges=[EdgeSpec(u="n0", v="n2")],
                   positions={"n0": (0, 0), "n1": (0.5, 0), "n2": (1, 0)})
    bad = score_layout(sc, sc.positions)
    assert bad.edge_through_node == 1 and not bad.is_legible
    moved = dict(sc.positions) | {"n1": (0.5, 1.0)}
    assert score_layout(sc, moved).edge_through_node == 0


def test_repair_fixes_a_node_sitting_on_a_link():
    sc = SceneSpec(scene_id="s", seed=2,
                   nodes=[NodeSpec(id=f"n{i}", label=f"N{i}") for i in range(3)],
                   edges=[EdgeSpec(u="n0", v="n2")],
                   positions={"n0": (0, 0), "n1": (0.5, 0.004), "n2": (1, 0)})
    before = score_layout(sc, sc.positions)
    after = score_layout(sc, repair_positions(sc, sc.positions, canvas_for(3)))
    assert before.edge_through_node == 1 and after.edge_through_node == 0
    assert after.penalty < before.penalty


def test_layout_is_deterministic_for_a_scene():
    sc = generate(load_gen_config("medium"), seed=4)
    assert best_positions(sc)[0] == best_positions(sc)[0]


def test_canvas_grows_with_the_graph_but_is_capped():
    small, big = canvas_for(6), canvas_for(40)
    assert big[0] > small[0] and big[0] / small[0] <= 1.4


def test_number_labels_do_not_sit_on_nodes_or_each_other():
    sc = generate(load_gen_config("medium"), seed=12)
    sc = sc.model_copy(update={"edges": [e.model_copy(update={"weight": 5}) for e in sc.edges]})
    pos, score, _ = best_positions(sc)
    labels = edge_label_rects(sc, affine_to_pixels(pos, *canvas_for(len(sc.nodes)), 64))
    assert len(labels) == len(sc.edges)
    assert score.label_collisions == 0


def test_every_layout_family_produces_usable_coordinates():
    sc = generate(load_gen_config("easy"), seed=3)
    for fam in ("spring", "kamada_kawai", "circular", "shell", "spiral"):
        pos = raw_layout(sc, fam, seed=1)
        assert set(pos) == {n.id for n in sc.nodes}
        assert all(math.isfinite(x) and math.isfinite(y) for x, y in pos.values())


# ------------------------------------------------------------------------------------ renderer
def test_render_writes_an_image_with_a_box_for_every_node_and_link(tmp_path):
    sc = _scene()
    r = render_scene(sc, tmp_path / "s1.png")
    assert r.path.exists()
    assert Image.open(r.path).size == (r.width, r.height)
    assert {n.id for n in sc.nodes} <= set(r.boxes)
    assert all(f"{e.u}-{e.v}" in r.boxes for e in sc.edges)


def test_render_refuses_a_scene_without_positions(tmp_path):
    sc = _scene().model_copy(update={"positions": None})
    with pytest.raises(ValueError, match="positions"):
        render_scene(sc, tmp_path / "x.png")


def test_every_evidence_box_lands_on_drawn_ink(tmp_path):
    """The ablation gate paints these boxes out, so a box a few pixels off silently produces an
    item whose evidence cannot be removed. Checked on real generated scenes, not a toy."""
    cfg = load_gen_config("medium")
    for seed in (31, 32, 33):
        sc = generate(cfg, seed=seed)
        pos, _, _ = best_positions(sc, attempts=3)
        sc = sc.model_copy(update={"positions": pos})
        r = render_scene(sc, tmp_path / f"{sc.scene_id}.png")
        arr = np.array(Image.open(r.path).convert("RGB"))
        bg = background_color(arr)
        ink = np.abs(arr.astype(int) - bg.astype(int)).max(axis=2) > 24
        for ref, (x, y, w, h) in r.boxes.items():
            region = ink[max(0, int(y)):int(y + h), max(0, int(x)):int(x + w)]
            assert region.size and region.mean() > 0.002, f"{ref} box has no ink"


def test_attach_boxes_raises_rather_than_dropping_evidence(tmp_path):
    sc = _scene()
    r = render_scene(sc, tmp_path / "s1.png")
    item = QAItem(item_id="i1", scene_id="s1", level=1, task_type="t", capability="c",
                  question="q", answer="yes", answer_type="bool",
                  evidence={"nodes": ["n0"], "edges": [("n0", "n1")]})
    assert len(attach_boxes(item, r.boxes).evidence_boxes) == 2
    reversed_item = item.model_copy(update={"evidence": EvidenceRef(nodes=[], edges=[("n1", "n0")])})
    assert len(attach_boxes(reversed_item, r.boxes).evidence_boxes) == 1
    missing = item.model_copy(update={"evidence": EvidenceRef(nodes=["n9"], edges=[])})
    with pytest.raises(KeyError):
        attach_boxes(missing, r.boxes)


def test_boxes_satisfy_the_ablation_gate(tmp_path):
    sc = generate(load_gen_config("easy"), seed=41)
    pos, _, _ = best_positions(sc, attempts=3)
    sc = sc.model_copy(update={"positions": pos})
    r = render_scene(sc, tmp_path / f"{sc.scene_id}.png")
    e = sc.edges[0]
    item = QAItem(item_id="i", scene_id=sc.scene_id, level=1, task_type="t", capability="c",
                  question="q", answer="yes", answer_type="bool",
                  evidence={"nodes": [e.u], "edges": [(e.u, e.v)]})
    assert ablation_check(attach_boxes(item, r.boxes), sc, r.path).passed


def test_a_twin_image_differs_only_where_the_link_changed(tmp_path):
    """Twins copy their positions, so the two pictures must be identical apart from one link."""
    sc = generate(load_gen_config("easy"), seed=44)
    pos, _, _ = best_positions(sc, attempts=3)
    sc = sc.model_copy(update={"positions": pos})
    drop = sc.edges[0]
    twin = sc.model_copy(update={"scene_id": sc.scene_id + "-tw", "edges": sc.edges[1:]})
    a = np.array(Image.open(render_scene(sc, tmp_path / "a.png").path).convert("L"), dtype=int)
    b = np.array(Image.open(render_scene(twin, tmp_path / "b.png").path).convert("L"), dtype=int)
    changed = np.abs(a - b) > 20
    assert changed.any(), "removing a link changed nothing in the picture"
    assert changed.mean() < 0.06, "the whole picture moved; twins must keep their positions"
    ys, xs = np.nonzero(changed)
    px = affine_to_pixels(pos, a.shape[1], a.shape[0], 64)
    p, q = px[drop.u], px[drop.v]
    far = max(point_segment_distance((float(x), float(y)), p, q) for x, y in zip(xs, ys))
    assert far < 60, "pixels changed far away from the edited link"


# --------------------------------------------------------------------------------------- gates
def _item(sc):
    return QAItem(item_id="i", scene_id=sc.scene_id, level=1, task_type="t", capability="c",
                  question="q", answer="yes", answer_type="bool")


def test_render_consistency_passes_a_real_render_and_fails_a_wiped_link(tmp_path):
    sc = generate(load_gen_config("easy"), seed=51)
    pos, _, _ = best_positions(sc, attempts=3)
    sc = sc.model_copy(update={"positions": pos})
    r = render_scene(sc, tmp_path / f"{sc.scene_id}.png")
    assert check_render_consistency(_item(sc), sc, tmp_path).passed

    # paint one link out, as a renderer that silently dropped an edge would
    img = Image.open(r.path).convert("RGB")
    arr = np.array(img)
    e = sc.edges[0]
    px = affine_to_pixels(pos, r.width, r.height, 64)
    a, b = px[e.u], px[e.v]
    for i in range(201):
        t = i / 200
        x, y = int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t)
        arr[max(0, y - 7):y + 7, max(0, x - 7):x + 7] = 255
    Image.fromarray(arr).save(tmp_path / f"{sc.scene_id}.png")
    res = check_render_consistency(_item(sc), sc, tmp_path)
    assert not res.passed and "missing" in res.reason


def test_render_consistency_fails_when_the_image_is_absent(tmp_path):
    sc = _scene()
    assert not check_render_consistency(_item(sc), sc, tmp_path).passed


def test_legibility_rejects_overlapping_nodes_and_a_link_through_a_node(tmp_path):
    overlap = _scene(positions={"n0": (0, 0), "n1": (0.002, 0), "n2": (1, 1), "n3": (0, 1)})
    render_scene(overlap, tmp_path / "s1.png")
    res = check_legibility(_item(overlap), overlap, tmp_path)
    assert not res.passed and "overlap" in res.reason

    through = SceneSpec(scene_id="s1", seed=1,
                        nodes=[NodeSpec(id=f"n{i}", label=f"N{i}") for i in range(3)],
                        edges=[EdgeSpec(u="n0", v="n2")],
                        positions={"n0": (0, 0), "n1": (0.5, 0), "n2": (1, 0)})
    render_scene(through, tmp_path / "s1.png")
    res2 = check_legibility(_item(through), through, tmp_path)
    assert not res2.passed and "passes through" in res2.reason


def test_legibility_accepts_a_searched_layout(tmp_path):
    sc = generate(load_gen_config("medium"), seed=61)
    pos, _, _ = best_positions(sc)
    sc = sc.model_copy(update={"positions": pos})
    render_scene(sc, tmp_path / f"{sc.scene_id}.png")
    assert check_legibility(_item(sc), sc, tmp_path).passed


def test_a_link_may_not_carry_both_a_weight_and_a_capacity(tmp_path):
    sc = _scene()
    assert check_single_edge_number(_item(sc), sc, tmp_path).passed
    both = sc.model_copy(update={"edges": [e.model_copy(update={"weight": 2, "capacity": 3})
                                           for e in sc.edges]})
    res = check_single_edge_number(_item(both), both, tmp_path)
    assert not res.passed and "capacity" in res.reason


def test_generator_never_emits_both_a_weight_and_a_capacity():
    for name in ("easy", "medium", "hard"):
        cfg = load_gen_config(name)
        for seed in range(60):
            sc = generate(cfg, seed=seed)
            assert not (sc.is_weighted and sc.has_capacity), f"{name}/{seed}"
