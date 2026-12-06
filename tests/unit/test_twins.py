import random

import pytest

from fixtures.tiny import make_connected, make_tiny
from twinfactory.scene.generator import generate_many, load_gen_config
from twinfactory.scene.mutations import MutationError, apply_mutation, candidate_mutations
from twinfactory.schemas import Mutation
from twinfactory.tasks.programs import answer_for
from twinfactory.tasks.question_gen import generate_items, load_task_mix, load_templates
from twinfactory.tasks.twins import make_twin


def test_apply_mutation_changes_exactly_one_edge():
    s = make_tiny()
    t = apply_mutation(s, Mutation(kind="remove_edge", u="n2", v="n1"))
    assert len(t.edges) == len(s.edges) - 1 and t.scene_id == "tiny-tw"
    assert [n.model_dump() for n in t.nodes] == [n.model_dump() for n in s.nodes]
    t2 = apply_mutation(s, Mutation(kind="add_edge", u="n0", v="n5"))
    assert t2.find_edge("n0", "n5") is not None and len(t2.edges) == len(s.edges) + 1
    with pytest.raises(MutationError):
        apply_mutation(s, Mutation(kind="add_edge", u="n0", v="n1"))   # already there
    with pytest.raises(MutationError):
        apply_mutation(s, Mutation(kind="remove_edge", u="n0", v="n5"))


def test_positions_are_preserved_in_twins():
    s = make_tiny()
    pos = {n.id: (float(i), float(i * i)) for i, n in enumerate(s.nodes)}
    s = s.model_copy(update={"positions": pos})
    t = apply_mutation(s, Mutation(kind="remove_edge", u="n0", v="n1"))
    assert t.positions == pos


def test_twin_flips_a_known_answer():
    s = make_connected()   # bridges C-D, D-E
    items = generate_items(s, load_task_mix(), load_templates())
    rng = random.Random(1)
    done = 0
    for it in items:
        res = make_twin(s, it, rng)
        if res is None:
            continue
        twin_spec, twin_item, pair = res
        assert twin_item.question == it.question and twin_item.params == it.params
        assert twin_item.answer != it.answer
        # independent recomputation on the mutated scene
        assert twin_item.answer == answer_for(twin_spec, it.task_type, it.params)
        assert pair.base_answer == it.answer and pair.twin_answer == twin_item.answer
        done += 1
    assert done >= 1


@pytest.mark.parametrize("diff", ["easy", "medium"])
def test_twin_success_rate_and_validity(diff):
    mix, tpl = load_task_mix(), load_templates()
    tried = ok = 0
    for spec in generate_many(load_gen_config(diff), 25, 21):
        rng = random.Random(spec.seed)
        for it in generate_items(spec, mix, tpl):
            if it.task_type == "edge_list":
                continue
            tried += 1
            res = make_twin(spec, it, rng)
            if res:
                ok += 1
                ts, ti, pair = res
                assert ti.answer == answer_for(ts, it.task_type, it.params)
                assert ti.answer != it.answer
                assert abs(len(ts.edges) - len(spec.edges)) <= 1   # one edit at most
    assert ok / tried > 0.6, (ok, tried)
