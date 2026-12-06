"""Answers must not depend on the order nodes/edges are listed in, and generation is pure."""
import random

from hypothesis import given, settings, strategies as st

from twinfactory.scene.generator import generate, load_gen_config
from twinfactory.tasks.programs import answer_for
from twinfactory.tasks.question_gen import generate_items, load_task_mix, load_templates

MIX, TPL = load_task_mix(), load_templates()


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10**6), diff=st.sampled_from(["easy", "medium", "hard"]), shuffle_seed=st.integers(0, 999))
def test_answers_invariant_under_listing_order(seed, diff, shuffle_seed):
    spec = generate(load_gen_config(diff), seed)
    items = generate_items(spec, MIX, TPL)
    rng = random.Random(shuffle_seed)
    nodes, edges = list(spec.nodes), list(spec.edges)
    rng.shuffle(nodes)
    rng.shuffle(edges)
    shuffled = spec.model_copy(update={"nodes": nodes, "edges": edges})
    for it in items:
        if it.task_type != "edge_list":
            assert answer_for(shuffled, it.task_type, it.params) == it.answer


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10**6), diff=st.sampled_from(["easy", "medium", "hard"]))
def test_generation_is_pure(seed, diff):
    cfg = load_gen_config(diff)
    a, b = generate(cfg, seed), generate(cfg, seed)
    assert a == b
    assert [i.model_dump() for i in generate_items(a, MIX, TPL)] == [i.model_dump() for i in generate_items(b, MIX, TPL)]
