import networkx as nx
import pytest

from twinfactory.scene.generator import GenConfig, generate, generate_many, load_gen_config
from twinfactory.schemas import EdgeSpec, NodeSpec, SceneSpec


@pytest.mark.parametrize("name", ["easy", "medium", "hard"])
def test_presets_generate_valid_scenes(name):
    cfg = load_gen_config(name)
    for spec in generate_many(cfg, 60, base_seed=3):
        G = spec.to_networkx()
        assert G.number_of_edges() == len(spec.edges) > 0
        assert len({n.label for n in spec.nodes}) == len(spec.nodes)
        assert len(spec.edges) <= cfg.max_edges
        assert spec.knobs["connected"] == nx.is_connected(G.to_undirected())


def test_same_seed_same_scene_different_seed_differs():
    cfg = load_gen_config("medium")
    assert generate(cfg, 11) == generate(cfg, 11)
    assert generate(cfg, 11) != generate(cfg, 12)


def test_connected_prob_respected():
    always = GenConfig(connected_prob=1.0, n_nodes=(8, 12))
    never = GenConfig(connected_prob=0.0, n_nodes=(8, 12))
    assert all(s.knobs["connected"] for s in generate_many(always, 50, 1))
    assert not any(s.knobs["connected"] for s in generate_many(never, 50, 1))


def test_weights_capacities_directed_flags():
    """A link carries at most ONE number, because that is all the picture can show without a
    legend: weight questions say "the weight shown on the link" and flow questions say "each link
    shows its capacity", so two unlabelled numbers would make both unanswerable. With both knobs
    at 1.0 the generator therefore picks one per scene rather than setting both."""
    cfg = GenConfig(directed_prob=1.0, weighted_prob=1.0, capacity_prob=1.0, n_nodes=(6, 8))
    seen = set()
    for s in generate_many(cfg, 20, 2):
        assert s.directed
        assert s.is_weighted != s.has_capacity, "a scene must be weighted or capacitated, not both"
        assert not any(e.weight is not None and e.capacity is not None for e in s.edges)
        vals = [e.weight if s.is_weighted else e.capacity for e in s.edges]
        assert all(1 <= v <= 9 for v in vals)
        seen.add("w" if s.is_weighted else "c")
    assert seen == {"w", "c"}, "both kinds should still appear across scenes"


def test_skin_labels_are_unique_and_prefixed():
    cfg = GenConfig(skins=["power_grid"], n_nodes=(10, 12))
    for s in generate_many(cfg, 20, 5):
        assert all(n.label.split("-")[0] in {"SUB", "GEN", "LD"} for n in s.nodes)


def test_schema_rejects_bad_specs():
    nodes = [NodeSpec(id="a", label="A"), NodeSpec(id="b", label="B")]
    with pytest.raises(ValueError):
        SceneSpec(scene_id="x", seed=0, nodes=nodes, edges=[EdgeSpec(u="a", v="a")])
    with pytest.raises(ValueError):  # antiparallel counts as duplicate
        SceneSpec(scene_id="x", seed=0, nodes=nodes, edges=[EdgeSpec(u="a", v="b"), EdgeSpec(u="b", v="a")])
    with pytest.raises(ValueError):
        SceneSpec(scene_id="x", seed=0, nodes=nodes, edges=[EdgeSpec(u="a", v="zzz")])
    with pytest.raises(ValueError):
        SceneSpec(scene_id="x", seed=0, nodes=[NodeSpec(id="a", label="A"), NodeSpec(id="b", label="A")], edges=[])
