"""Hand-built scenes with answers worked out on paper (independent of the solvers)."""
from twinfactory.schemas import EdgeSpec, NodeSpec, SceneSpec


def make_tiny(directed=False, weighted=False, capacity=False, extra=None) -> SceneSpec:
    # Layout:  A - B - C - D        E - F  (separate component)
    #              \\_ C ... plus B - D to form a triangle B,C,D
    nodes = [NodeSpec(id=f"n{i}", label=l) for i, l in enumerate("ABCDEF")]
    pairs = [("n0", "n1"), ("n1", "n2"), ("n2", "n3"), ("n1", "n3"), ("n4", "n5")]
    pairs += extra or []
    edges = []
    for k, (u, v) in enumerate(pairs):
        edges.append(EdgeSpec(u=u, v=v, weight=(k + 1) if weighted else None,
                              capacity=(k + 2) if capacity else None))
    return SceneSpec(scene_id="tiny", seed=0, directed=directed, nodes=nodes, edges=edges)


def make_connected() -> SceneSpec:
    # path A-B-C-D-E plus chord A-C : bridges C-D, D-E ; cut nodes C, D
    nodes = [NodeSpec(id=f"n{i}", label=l) for i, l in enumerate("ABCDE")]
    pairs = [("n0", "n1"), ("n1", "n2"), ("n2", "n3"), ("n3", "n4"), ("n0", "n2")]
    return SceneSpec(scene_id="conn", seed=0, nodes=nodes,
                     edges=[EdgeSpec(u=u, v=v) for u, v in pairs])
