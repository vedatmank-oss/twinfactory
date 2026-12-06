"""The independent solver must agree with M1's answer engine on every generated item.

Thousands of items across all difficulty levels, with positions (so the crossing tasks run) and
with twin scenes. Any disagreement means a bug in one of the two implementations.
"""
import collections

import networkx as nx
import pytest

from fixtures.tiny import make_connected, make_tiny
from twinfactory.scene.generator import load_gen_config
from twinfactory.schemas import QAItem
from twinfactory.tasks.probe import make_probe_item
from twinfactory.tasks.programs import PROGRAMS
from twinfactory.tasks.question_gen import generate_dataset
from twinfactory.utils.seeding import derive_seed
from twinfactory.validate.redundant_solver import SOLVERS, check_item, solve_independent


def spring(spec):
    pos = nx.spring_layout(spec.to_networkx().to_undirected(), seed=derive_seed(spec.seed, "layout") % 10**6)
    return {k: (float(v[0]), float(v[1])) for k, v in pos.items()}


@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_agrees_with_answer_engine_on_generated_data(difficulty):
    ds = generate_dataset(120, load_gen_config(difficulty), base_seed=31, positions_fn=spring)
    scenes = {s.scene_id: s for s in ds.scenes}
    seen = collections.Counter()
    for it in ds.items:
        res = check_item(it, scenes[it.scene_id])
        assert res.passed, (it.item_id, it.task_type, res.reason)
        seen[it.task_type] += 1
    assert sum(seen.values()) > 1000
    if difficulty == "hard":
        assert seen["edges_cross"] > 20 and seen["max_flow"] > 5 and seen["edge_list"] > 5


def test_every_program_has_an_independent_solver():
    assert set(PROGRAMS) | {"edge_list"} == set(SOLVERS)


def test_hand_checked_values():
    s = make_connected()    # A-B, B-C, C-D, D-E, A-C
    assert solve_independent(s, "count_bridges", {}) == "2"
    assert solve_independent(s, "count_cut_nodes", {}) == "2"
    assert solve_independent(s, "connected_after_removal", {"x": "n2"}) == "no"
    t = make_tiny(weighted=True)
    assert solve_independent(t, "weighted_shortest_length", {"s": "n0", "t": "n3"}) == "5"
    assert solve_independent(t, "num_components", {}) == "2"
    assert solve_independent(t, "highest_degree_node", {}) == "B"
    probe = make_probe_item(t)
    assert solve_independent(t, "edge_list", {}) == probe.answer


def test_detects_a_corrupted_answer_and_unusable_items():
    s = make_connected()
    good = QAItem(item_id="i", scene_id="conn", level=4, task_type="count_bridges", capability="c",
                  question="q", answer="2", answer_type="int")
    assert check_item(good, s).passed
    bad = good.model_copy(update={"answer": "3"})
    r = check_item(bad, s)
    assert not r.passed and "disagreement" in r.reason and r.details["independent"] == "2"
    weird = good.model_copy(update={"task_type": "mystery"})
    assert not check_item(weird, s).passed
    missing = good.model_copy(update={"task_type": "degree_of", "params": {"x": "zzz"}})
    assert "could not answer" in check_item(missing, s).reason
