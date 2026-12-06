"""Regressions found by M3's validation gates when run on M1's generator output."""
import collections

import networkx as nx
import pytest

from twinfactory.scene.generator import load_gen_config
from twinfactory.tasks.question_gen import ItemBalancer, generate_dataset
from twinfactory.utils.seeding import derive_seed
from twinfactory.validate.balance import check_balance
from twinfactory.validate import construction


def spring(spec):
    pos = nx.spring_layout(spec.to_networkx().to_undirected(), seed=derive_seed(spec.seed, "layout") % 10**6)
    return {k: (float(v[0]), float(v[1])) for k, v in pos.items()}


@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_every_task_type_is_balanced_not_just_the_overall_yes_share(difficulty):
    ds = generate_dataset(150, load_gen_config(difficulty), base_seed=5, positions_fn=spring)
    rep = check_balance(ds.items)
    assert rep.passed, rep.problems
    per_task_yes = collections.defaultdict(list)
    for it in ds.items:
        if it.answer_type == "bool" and it.twin_of is None:
            per_task_yes[it.task_type].append(it.answer == "yes")
    for task, vals in per_task_yes.items():
        if len(vals) >= 20:
            assert 0.40 <= sum(vals) / len(vals) <= 0.60, (task, sum(vals) / len(vals))


def test_balancer_caps_a_dominant_answer_and_steers_polarity():
    b = ItemBalancer(cap=0.4, warmup=5)
    for _ in range(5):
        b.record("shortest_path_length", "2", "int")
    assert not b.accepts("shortest_path_length", "2", "int")     # would exceed the cap
    assert b.accepts("shortest_path_length", "3", "int")
    assert b.accepts("other_program", "2", "int")                # caps are per program
    assert b.want_yes("p") is True
    b.record("p", "yes", "bool")
    assert b.want_yes("p") is False
    b.record("p", "no", "bool")
    assert b.want_yes("p") is True


def test_no_twin_has_an_empty_set_answer_and_all_items_pass_construction():
    ds = generate_dataset(120, load_gen_config("medium"), base_seed=9, positions_fn=spring)
    scenes = {s.scene_id: s for s in ds.scenes}
    for it in ds.items:
        if it.answer_type == "node_list":
            assert it.answer != "", it.item_id
        assert construction.check_item(it, scenes[it.scene_id]).passed, it.item_id
