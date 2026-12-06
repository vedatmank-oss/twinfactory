import random

import pytest

from fixtures.tiny import make_connected, make_tiny
from twinfactory.schemas import EdgeSpec, NodeSpec, SceneSpec
from twinfactory.tasks.programs import (
    NotApplicable, PROGRAMS, answer_for, segments_cross,
)


def ans(spec, name, **p):
    return answer_for(spec, name, p)


# ids: A=n0 B=n1 C=n2 D=n3 E=n4 F=n5
def test_l1_hand_checked():
    s = make_tiny()
    assert ans(s, "count_nodes") == "6"
    assert ans(s, "count_edges") == "5"
    assert ans(s, "degree_of", x="n1") == "3"      # B: A, C, D
    assert ans(s, "degree_of", x="n4") == "1"
    assert ans(s, "highest_degree_node") == "B"
    assert ans(s, "count_leaves") == "3"           # A, E, F


def test_l2_hand_checked():
    s = make_tiny(weighted=True)
    assert ans(s, "is_adjacent", a="n0", b="n1") == "yes"
    assert ans(s, "is_adjacent", a="n0", b="n3") == "no"
    assert ans(s, "edge_weight", a="n2", b="n1") == "2"   # 2nd edge, order-insensitive
    assert ans(s, "neighbors_of", x="n1") == "A, C, D"
    with pytest.raises(NotApplicable):
        ans(s, "edge_weight", a="n0", b="n5")             # no such edge


def test_l3_hand_checked():
    s = make_tiny(weighted=True)
    assert ans(s, "path_exists", s="n0", t="n3") == "yes"
    assert ans(s, "path_exists", s="n0", t="n4") == "no"
    assert ans(s, "shortest_path_length", s="n0", t="n3") == "2"   # A-B-D
    # weights: AB=1 BC=2 CD=3 BD=4 EF=5 ; A->D: via B,D = 1+4 = 5 ; via B,C,D = 1+2+3 = 6
    assert ans(s, "weighted_shortest_length", s="n0", t="n3") == "5"
    assert ans(s, "num_components") == "2"
    with pytest.raises(NotApplicable):
        ans(s, "shortest_path_length", s="n0", t="n4")


def test_l4_hand_checked():
    s = make_connected()   # A-B, B-C, C-D, D-E, A-C
    assert ans(s, "count_bridges") == "2"          # C-D, D-E
    assert ans(s, "count_cut_nodes") == "2"        # C, D
    assert ans(s, "connected_after_removal", x="n2") == "no"    # removing C isolates D,E
    assert ans(s, "connected_after_removal", x="n1") == "yes"   # removing B keeps A-C-D-E
    assert ans(s, "path_avoiding", s="n0", t="n2", x="n1") == "yes"   # A-C chord
    assert ans(s, "path_avoiding", s="n0", t="n4", x="n3") == "no"
    with pytest.raises(NotApplicable):
        ans(make_tiny(), "count_bridges")           # disconnected scene


def test_max_flow_hand_checked():
    # s->a (3), s->b (2), a->t (2), b->t (3), a->b (1): max flow = 5
    nodes = [NodeSpec(id=i, label=i.upper()) for i in ("s", "a", "b", "t")]
    edges = [EdgeSpec(u="s", v="a", capacity=3), EdgeSpec(u="s", v="b", capacity=2),
             EdgeSpec(u="a", v="t", capacity=2), EdgeSpec(u="b", v="t", capacity=3),
             EdgeSpec(u="a", v="b", capacity=1)]
    s = SceneSpec(scene_id="f", seed=0, directed=True, nodes=nodes, edges=edges)
    assert ans(s, "max_flow", s="s", t="t") == "5"
    # undirected: each link carries c in either direction; min cut around s is 3+2
    u = s.model_copy(update={"directed": False})
    assert ans(u, "max_flow", s="s", t="t") == "5"


def test_directed_tasks():
    s = make_tiny(directed=True)
    assert ans(s, "edge_direction", a="n0", b="n1") == "yes"
    assert ans(s, "edge_direction", a="n1", b="n0") == "no"
    assert ans(s, "path_exists", s="n0", t="n3") == "yes"
    assert ans(s, "path_exists", s="n3", t="n0") == "no"   # arrows only point forward


def test_segments_cross_geometry():
    assert segments_cross((0, 0), (2, 2), (0, 2), (2, 0))          # X shape
    assert not segments_cross((0, 0), (1, 1), (2, 2), (3, 3))      # collinear, disjoint
    assert not segments_cross((0, 0), (2, 0), (2, 0), (2, 2))      # touching at an endpoint
    assert not segments_cross((0, 0), (1, 0), (0, 1), (1, 1))      # parallel


def test_crossing_tasks_use_positions():
    nodes = [NodeSpec(id=f"n{i}", label="ABCD"[i]) for i in range(4)]
    edges = [EdgeSpec(u="n0", v="n2"), EdgeSpec(u="n1", v="n3")]
    pos = {"n0": (0, 0), "n1": (0, 2), "n2": (2, 2), "n3": (2, 0)}   # X shape
    s = SceneSpec(scene_id="x", seed=0, nodes=nodes, edges=edges, positions=pos)
    assert ans(s, "edges_cross", a="n0", b="n2", c="n1", d="n3") == "yes"
    assert ans(s, "count_crossings") == "1"
    flat = s.model_copy(update={"positions": {"n0": (0, 0), "n1": (0, 2), "n2": (2, 0), "n3": (2, 2)}})
    assert ans(flat, "edges_cross", a="n0", b="n2", c="n1", d="n3") == "no"
    assert not PROGRAMS["edges_cross"].eligible(make_tiny())   # no positions -> skipped


def test_every_program_samples_and_solves_on_generated_scenes():
    from twinfactory.scene.generator import generate_many, load_gen_config

    covered = set()
    rng = random.Random(0)
    for diff in ("easy", "medium", "hard"):
        for spec in generate_many(load_gen_config(diff), 40, 9):
            G = spec.to_networkx()
            for p in PROGRAMS.values():
                if not p.eligible(spec):
                    continue
                params = p.sample(spec, G, rng)
                if params is None:
                    continue
                a = p.solve(spec, G, params)
                assert a != ""
                if p.answer_type == "bool":
                    assert a in ("yes", "no")
                if p.answer_type == "int":
                    assert a.isdigit()
                p.evidence(spec, G, params)
                covered.add(p.name)
    assert covered >= set(PROGRAMS) - {"edges_cross", "count_crossings"}
