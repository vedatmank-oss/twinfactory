"""One-change edits used to build twin scenes (minimal pairs).

A twin keeps every node position (spec.positions is copied), so the only visual difference
between a scene and its twin is the single mutation.
"""
from __future__ import annotations

import random
from itertools import combinations

from twinfactory.schemas import EdgeSpec, Mutation, SceneSpec


class MutationError(ValueError):
    pass


def apply_mutation(spec: SceneSpec, m: Mutation) -> SceneSpec:
    """Return a new, re-validated SceneSpec with exactly one change applied."""
    data = spec.model_dump()
    edges = [EdgeSpec(**e) for e in data["edges"]]
    key = {m.u, m.v}
    idx = next((i for i, e in enumerate(edges) if {e.u, e.v} == key), None)

    if m.kind == "remove_edge":
        if idx is None:
            raise MutationError("edge to remove does not exist")
        edges.pop(idx)
    elif m.kind == "add_edge":
        if idx is not None:
            raise MutationError("edge already exists")
        edges.append(EdgeSpec(u=m.u, v=m.v, weight=m.weight, capacity=m.capacity,
                              style=m.style or (edges[0].style if edges else "solid")))
    elif m.kind == "change_weight":
        if idx is None or m.weight is None or edges[idx].weight is None:
            raise MutationError("cannot change weight")
        if edges[idx].weight == m.weight:
            raise MutationError("weight unchanged")
        edges[idx] = edges[idx].model_copy(update={"weight": m.weight})
    elif m.kind == "flip_direction":
        if idx is None or not spec.directed:
            raise MutationError("cannot flip")
        e = edges[idx]
        edges[idx] = e.model_copy(update={"u": e.v, "v": e.u})
    else:  # pragma: no cover
        raise MutationError(f"unknown mutation {m.kind}")

    data["edges"] = [e.model_dump() for e in edges]
    data["scene_id"] = f"{spec.scene_id}-tw"
    data["knobs"] = {**spec.knobs, "twin_of": spec.scene_id, "mutation": m.kind,
                     "n_edges": len(edges)}
    return SceneSpec.model_validate(data)


def candidate_mutations(spec: SceneSpec, rng: random.Random, focus: set[str] | None = None,
                        max_additions: int = 25) -> list[Mutation]:
    """Plausible single edits, most relevant first (edits touching `focus` nodes lead)."""
    focus = focus or set()

    def touches(a: str, b: str) -> bool:
        return a in focus or b in focus

    existing = [(e.u, e.v) for e in spec.edges]
    removals = [Mutation(kind="remove_edge", u=u, v=v) for u, v in existing]
    rng.shuffle(removals)
    removals.sort(key=lambda m: not touches(m.u, m.v))

    ids = sorted(n.id for n in spec.nodes)
    present = {frozenset(p) for p in existing}
    non = [(a, b) for a, b in combinations(ids, 2) if frozenset((a, b)) not in present]
    rng.shuffle(non)
    non.sort(key=lambda p: not touches(*p))
    sample_w = [e.weight for e in spec.edges if e.weight is not None]
    sample_c = [e.capacity for e in spec.edges if e.capacity is not None]
    style = spec.edges[0].style if spec.edges else "solid"
    additions = []
    for a, b in non[:max_additions]:
        a, b = (a, b) if rng.random() < 0.5 else (b, a)
        additions.append(Mutation(
            kind="add_edge", u=a, v=b, style=style,
            weight=rng.randint(1, 9) if spec.is_weighted else None,
            capacity=rng.randint(1, 9) if spec.has_capacity else None))
    extra: list[Mutation] = []
    if spec.is_weighted and sample_w:
        for e in spec.edges:
            new_w = rng.choice([w for w in range(1, 10) if w != e.weight])
            extra.append(Mutation(kind="change_weight", u=e.u, v=e.v, weight=new_w))
        rng.shuffle(extra)
        extra.sort(key=lambda m: not touches(m.u, m.v))
    if spec.directed:
        flips = [Mutation(kind="flip_direction", u=e.u, v=e.v) for e in spec.edges]
        rng.shuffle(flips)
        flips.sort(key=lambda m: not touches(m.u, m.v))
        extra.extend(flips)
    return removals + additions + extra
