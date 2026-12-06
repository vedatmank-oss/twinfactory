import re
import string

from twinfactory.scene.generator import generate_many, load_gen_config
from twinfactory.schemas import QAItem
from twinfactory.tasks.paraphrase import preserves_content
from twinfactory.tasks.programs import PROGRAMS, answer_for
from twinfactory.tasks.question_gen import (
    generate_dataset, generate_items, load_task_mix, load_templates, render_question,
)


def test_every_program_has_templates_and_slots_match_params():
    tpl = load_templates()
    assert set(tpl) == set(PROGRAMS)
    expected = {  # slot names each program's sampler provides
        "degree_of": {"x"}, "neighbors_of": {"x"}, "is_adjacent": {"a", "b"}, "edge_weight": {"a", "b"},
        "path_exists": {"s", "t"}, "shortest_path_length": {"s", "t"}, "weighted_shortest_length": {"s", "t"},
        "connected_after_removal": {"x"}, "path_avoiding": {"s", "t", "x"}, "max_flow": {"s", "t"},
        "edges_cross": {"a", "b", "c", "d"}, "edge_direction": {"a", "b"},
    }
    for name, texts in tpl.items():
        for t in texts:
            slots = {f for _, f, _, _ in string.Formatter().parse(t) if f}
            assert slots == expected.get(name, set()), (name, t)


def test_items_are_valid_and_answers_recompute():
    mix, tpl = load_task_mix(), load_templates()
    n = 0
    for diff in ("easy", "medium", "hard"):
        for spec in generate_many(load_gen_config(diff), 25, 4):
            labels = set(spec.label_of().values())
            for it in generate_items(spec, mix, tpl):
                QAItem.model_validate(it.model_dump())
                assert "{" not in it.question
                if it.task_type != "edge_list":
                    assert it.answer == answer_for(spec, it.task_type, it.params)
                if it.answer_type == "node":
                    assert it.answer in labels
                if it.answer_type == "node_list":
                    assert set(it.answer.split(", ")) <= labels
                n += 1
    assert n > 500


def test_dataset_is_deterministic_and_balanced():
    cfg = load_gen_config("medium")
    a = generate_dataset(40, cfg, base_seed=5)
    b = generate_dataset(40, cfg, base_seed=5)
    assert [i.model_dump() for i in a.items] == [i.model_dump() for i in b.items]
    yn = [i.answer for i in a.items if i.answer_type == "bool" and i.twin_of is None]
    share_yes = yn.count("yes") / len(yn)
    assert 0.45 < share_yes < 0.55, share_yes
    ids = [i.item_id for i in a.items]
    assert len(ids) == len(set(ids))
    sc = [s.scene_id for s in a.scenes]
    assert len(sc) == len(set(sc))


def test_paraphrase_guard():
    labels = ["SUB-3", "GEN-1", "A"]
    o = "Is there a route from SUB-3 to GEN-1 that avoids node A?"
    assert preserves_content(o, "Can SUB-3 still reach GEN-1 without passing through A?", labels)
    assert not preserves_content(o, "Can SUB-3 still reach GEN-2 without passing through A?", labels)
    assert not preserves_content("How many of 5 nodes?", "How many of 6 nodes?", labels)


def test_crossing_tasks_appear_with_positions_and_recompute():
    import networkx as nx

    def spring(spec):
        pos = nx.spring_layout(spec.to_networkx().to_undirected(), seed=spec.seed % 1000)
        return {k: (float(v[0]), float(v[1])) for k, v in pos.items()}

    ds = generate_dataset(40, load_gen_config("hard"), base_seed=8, positions_fn=spring)
    by_id = {s.scene_id: s for s in ds.scenes}
    l5 = [i for i in ds.items if i.task_type in ("edges_cross", "count_crossings")]
    assert len(l5) > 20
    for it in l5:
        assert it.answer == answer_for(by_id[it.scene_id], it.task_type, it.params)
    no_pos = generate_dataset(20, load_gen_config("hard"), base_seed=8)
    assert not any(i.task_type in ("edges_cross", "count_crossings") for i in no_pos.items)
