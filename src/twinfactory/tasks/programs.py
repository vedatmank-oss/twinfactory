"""Answer engine (Task 2): every ground-truth answer is computed from the SceneSpec by code.

A Program bundles: eligibility check, parameter sampler, solver and evidence extractor.
Solvers are pure functions of (spec, graph, params) and raise NotApplicable when the task
no longer makes sense (used by the twin builder to reject invalid mutations).
Question text lives in tasks/templates/*.yaml, never here.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

import networkx as nx

from twinfactory.schemas import EvidenceRef, SceneSpec

YES, NO = "yes", "no"

ANSWER_HINTS = {
    "bool": "Answer with exactly 'yes' or 'no'.",
    "int": "Answer with a single whole number.",
    "node": "Answer with a single node label exactly as shown.",
    "node_list": "Answer with node labels exactly as shown, sorted alphabetically, separated by ', '.",
    "edge_list": "Answer with a JSON list of [label, label] pairs.",
}


class NotApplicable(Exception):
    """The task cannot be answered/posed on this scene (e.g. after a mutation)."""


def _yn(b: bool) -> str:
    return YES if b else NO


def _und(G: nx.Graph) -> nx.Graph:
    return G.to_undirected() if G.is_directed() else G


def _need(G: nx.Graph, params: dict, *keys: str) -> None:
    for k in keys:
        if params.get(k) not in G:
            raise NotApplicable(f"node {params.get(k)!r} missing")


def _nodes(G: nx.Graph) -> list[str]:
    return sorted(G.nodes())


# ---- geometry (L5; needs spec.positions, edges drawn as straight segments) -----------------
def _orient(p, q, r) -> float:
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def segments_cross(p1, p2, p3, p4, eps: float = 1e-9) -> bool:
    """True if open segments p1p2 and p3p4 properly cross (touching/collinear do not count)."""
    d1, d2 = _orient(p3, p4, p1), _orient(p3, p4, p2)
    d3, d4 = _orient(p1, p2, p3), _orient(p1, p2, p4)
    return ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    )


def _disjoint_edge_pairs(spec: SceneSpec) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    es = [(e.u, e.v) for e in spec.edges]
    out = []
    for i in range(len(es)):
        for j in range(i + 1, len(es)):
            if not ({es[i][0], es[i][1]} & {es[j][0], es[j][1]}):
                out.append((es[i], es[j]))
    return out


def _crosses(spec: SceneSpec, e1, e2) -> bool:
    pos = spec.positions
    assert pos is not None
    return segments_cross(pos[e1[0]], pos[e1[1]], pos[e2[0]], pos[e2[1]])


# ---- program container -----------------------------------------------------------------------
@dataclass(frozen=True)
class Program:
    name: str
    level: int
    capability: str
    answer_type: str
    # yes/no programs also accept want_yes=True|False|None (target answer polarity, used to balance)
    sample: Callable[..., dict[str, Any] | None]
    solve: Callable[[SceneSpec, nx.Graph, dict[str, Any]], str]
    evidence: Callable[[SceneSpec, nx.Graph, dict[str, Any]], EvidenceRef]
    eligible: Callable[[SceneSpec], bool] = lambda spec: True


def _ev_all_nodes(spec, G, p):
    return EvidenceRef(nodes=[n.id for n in spec.nodes])


def _ev_all_edges(spec, G, p):
    return EvidenceRef(edges=[(e.u, e.v) for e in spec.edges])


def _ev_everything(spec, G, p):
    return EvidenceRef(nodes=[n.id for n in spec.nodes], edges=[(e.u, e.v) for e in spec.edges])


def _incident(G: nx.Graph, x: str) -> list[tuple[str, str]]:
    return [(u, v) for u, v in G.edges() if x in (u, v)]


# ===== L1: perception ======================================================================
def _s_none(spec, G, rng):
    return {}


def _count_nodes_solve(spec, G, p):
    return str(G.number_of_nodes())


def _count_edges_solve(spec, G, p):
    return str(G.number_of_edges())


def _s_degree(spec, G, rng):
    return {"x": rng.choice(_nodes(G))}


def _degree_solve(spec, G, p):
    _need(G, p, "x")
    return str(G.degree[p["x"]])  # DiGraph: in + out, i.e. links attached to the node


def _ev_degree(spec, G, p):
    return EvidenceRef(nodes=[p["x"]], edges=_incident(G, p["x"]))


def _unique_max_degree(G) -> str | None:
    deg = dict(G.degree())
    top = max(deg.values())
    best = [n for n, d in deg.items() if d == top]
    return best[0] if len(best) == 1 else None


def _s_highest(spec, G, rng):
    return {} if _unique_max_degree(G) else None


def _highest_solve(spec, G, p):
    n = _unique_max_degree(G)
    if n is None:
        raise NotApplicable("no unique highest-degree node")
    return spec.label_of()[n]


def _leaves_solve(spec, G, p):
    return str(sum(1 for _, d in G.degree() if d == 1))


# ===== L2: local structure =================================================================
def _s_adjacent(spec, G, rng, want_yes=None):
    if want_yes is None:
        want_yes = rng.random() < 0.5
    U = _und(G)
    nodes = _nodes(U)
    if want_yes:
        e = rng.choice(sorted(tuple(sorted(x)) for x in U.edges()))
        a, b = e if rng.random() < 0.5 else (e[1], e[0])
        return {"a": a, "b": b}
    non = [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:] if not U.has_edge(a, b)]
    if not non:
        return None
    a, b = rng.choice(non)
    return {"a": a, "b": b} if rng.random() < 0.5 else {"a": b, "b": a}


def _adjacent_solve(spec, G, p):
    _need(G, p, "a", "b")
    return _yn(_und(G).has_edge(p["a"], p["b"]))


def _ev_pair_edge(spec, G, p):
    return EvidenceRef(nodes=[p["a"], p["b"]], edges=[(p["a"], p["b"])] if spec.find_edge(p["a"], p["b"]) else [])


def _s_weight(spec, G, rng):
    e = rng.choice(spec.edges)
    a, b = (e.u, e.v) if rng.random() < 0.5 else (e.v, e.u)
    return {"a": a, "b": b}


def _weight_solve(spec, G, p):
    _need(G, p, "a", "b")
    e = spec.find_edge(p["a"], p["b"])
    if e is None or e.weight is None:
        raise NotApplicable("no weighted edge")
    return str(e.weight)


def _s_neighbors(spec, G, rng):
    U = _und(G)
    cands = [n for n in _nodes(U) if 1 <= U.degree[n] <= 6]
    return {"x": rng.choice(cands)} if cands else None


def _neighbors_solve(spec, G, p):
    _need(G, p, "x")
    lab = spec.label_of()
    return ", ".join(sorted(lab[n] for n in _und(G).neighbors(p["x"])))


# ===== L3: global topology =================================================================
def _pairs_by_length(G, min_hops: int) -> list[tuple[str, str]]:
    lengths = dict(nx.all_pairs_shortest_path_length(G))
    return sorted((s, t) for s in lengths for t, d in lengths[s].items() if s != t and d >= min_hops)


def _s_path_exists(spec, G, rng, want_yes=None):
    if want_yes is None:
        want_yes = rng.random() < 0.5
    lengths = dict(nx.all_pairs_shortest_path_length(G))
    nodes = _nodes(G)
    if want_yes:
        cands = sorted((s, t) for s in lengths for t, d in lengths[s].items() if d >= 2)
        if not cands:
            cands = sorted((s, t) for s in lengths for t, d in lengths[s].items() if d >= 1)
    else:
        cands = [(s, t) for s in nodes for t in nodes if s != t and t not in lengths[s]]
    if not cands:
        return None
    s, t = rng.choice(cands)
    return {"s": s, "t": t}


def _path_exists_solve(spec, G, p):
    _need(G, p, "s", "t")
    return _yn(nx.has_path(G, p["s"], p["t"]))


def _s_pair_reachable(spec, G, rng):
    cands = _pairs_by_length(G, 2) or _pairs_by_length(G, 1)
    if not cands:
        return None
    s, t = rng.choice(cands)
    return {"s": s, "t": t}


def _shortest_solve(spec, G, p):
    _need(G, p, "s", "t")
    try:
        return str(nx.shortest_path_length(G, p["s"], p["t"]))
    except nx.NetworkXNoPath as exc:
        raise NotApplicable("no path") from exc


def _wshortest_solve(spec, G, p):
    _need(G, p, "s", "t")
    if not spec.is_weighted:
        raise NotApplicable("not weighted")
    try:
        return str(nx.shortest_path_length(G, p["s"], p["t"], weight="weight"))
    except nx.NetworkXNoPath as exc:
        raise NotApplicable("no path") from exc


def _ev_path(weight: str | None):
    def ev(spec, G, p):
        try:
            path = nx.shortest_path(G, p["s"], p["t"], weight=weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return EvidenceRef(nodes=[p["s"], p["t"]])
        edges = []
        for u, v in zip(path, path[1:]):
            e = spec.find_edge(u, v)
            edges.append((e.u, e.v) if e else (u, v))
        return EvidenceRef(nodes=path, edges=edges)
    return ev


def _components_solve(spec, G, p):
    if G.is_directed():
        raise NotApplicable("undirected only")
    return str(nx.number_connected_components(G))


# ===== L4: resilience reasoning ============================================================
def _undirected_connected(spec: SceneSpec) -> bool:
    if spec.directed or len(spec.nodes) < 4:
        return False
    return nx.is_connected(spec.to_networkx())


def _s_still_connected(spec, G, rng, want_yes=None):
    aps = set(nx.articulation_points(G))
    want_still = (rng.random() < 0.5) if want_yes is None else want_yes
    cands = [x for x in _nodes(G) if (x not in aps) == want_still]
    return {"x": rng.choice(cands)} if cands else None


def _still_connected_solve(spec, G, p):
    _need(G, p, "x")
    if G.is_directed() or not nx.is_connected(G):
        raise NotApplicable("needs a connected undirected scene")
    H = G.copy()
    H.remove_node(p["x"])
    if H.number_of_nodes() < 2:
        raise NotApplicable("too small")
    return _yn(nx.is_connected(H))


def _bridges_solve(spec, G, p):
    if G.is_directed() or not nx.is_connected(G):
        raise NotApplicable("needs a connected undirected scene")
    return str(len(list(nx.bridges(G))))


def _cutnodes_solve(spec, G, p):
    if G.is_directed() or not nx.is_connected(G):
        raise NotApplicable("needs a connected undirected scene")
    return str(len(list(nx.articulation_points(G))))


def _s_avoiding(spec, G, rng, want_yes=None):
    if want_yes is None:
        want_yes = rng.random() < 0.5
    nodes = _nodes(G)
    if len(nodes) < 4:
        return None
    for _ in range(300):
        s, t, x = rng.sample(nodes, 3)
        H = G.copy()
        H.remove_node(x)
        if nx.has_path(H, s, t) == want_yes and nx.has_path(G, s, t):
            return {"s": s, "t": t, "x": x}
    return None


def _avoiding_solve(spec, G, p):
    _need(G, p, "s", "t", "x")
    if len({p["s"], p["t"], p["x"]}) < 3:
        raise NotApplicable("nodes must be distinct")
    H = G.copy()
    H.remove_node(p["x"])
    return _yn(nx.has_path(H, p["s"], p["t"]))


def _flow_graph(spec: SceneSpec) -> nx.DiGraph:
    F = nx.DiGraph()
    F.add_nodes_from(n.id for n in spec.nodes)
    for e in spec.edges:
        if e.capacity is None:
            raise NotApplicable("capacities missing")
        F.add_edge(e.u, e.v, capacity=e.capacity)
        if not spec.directed:
            F.add_edge(e.v, e.u, capacity=e.capacity)  # an undirected link carries c each way
    return F


def _s_flow(spec, G, rng):
    F = _flow_graph(spec)
    nodes = _nodes(F)
    for _ in range(60):
        s, t = rng.sample(nodes, 2)
        if nx.has_path(F, s, t) and nx.maximum_flow_value(F, s, t) > 0:
            return {"s": s, "t": t}
    return None


def _flow_solve(spec, G, p):
    _need(G, p, "s", "t")
    return str(nx.maximum_flow_value(_flow_graph(spec), p["s"], p["t"]))


# ===== L5: adversarial visuals (need positions) ============================================
def _has_positions(spec: SceneSpec) -> bool:
    return spec.positions is not None and len(spec.edges) >= 2


def _s_edges_cross(spec, G, rng, want_yes=None):
    if want_yes is None:
        want_yes = rng.random() < 0.5
    pairs = _disjoint_edge_pairs(spec)
    cands = [pr for pr in pairs if _crosses(spec, *pr) == want_yes]
    if not cands:
        return None
    e1, e2 = rng.choice(cands)
    if rng.random() < 0.5:
        e1 = (e1[1], e1[0])
    if rng.random() < 0.5:
        e2 = (e2[1], e2[0])
    return {"a": e1[0], "b": e1[1], "c": e2[0], "d": e2[1]}


def _edges_cross_solve(spec, G, p):
    _need(G, p, "a", "b", "c", "d")
    if spec.positions is None:
        raise NotApplicable("no positions")
    if spec.find_edge(p["a"], p["b"]) is None or spec.find_edge(p["c"], p["d"]) is None:
        raise NotApplicable("edge missing")
    return _yn(_crosses(spec, (p["a"], p["b"]), (p["c"], p["d"])))


def _ev_edges_cross(spec, G, p):
    return EvidenceRef(nodes=[p["a"], p["b"], p["c"], p["d"]], edges=[(p["a"], p["b"]), (p["c"], p["d"])])


def _count_crossings(spec: SceneSpec) -> int:
    return sum(1 for pr in _disjoint_edge_pairs(spec) if _crosses(spec, *pr))


def _s_count_crossings(spec, G, rng):
    return {} if _count_crossings(spec) <= 8 else None


def _crossings_solve(spec, G, p):
    if spec.positions is None:
        raise NotApplicable("no positions")
    return str(_count_crossings(spec))


def _s_direction(spec, G, rng, want_yes=None):
    e = rng.choice(spec.edges)
    if want_yes is None:
        want_yes = rng.random() < 0.5
    return {"a": e.u, "b": e.v} if want_yes else {"a": e.v, "b": e.u}


def _direction_solve(spec, G, p):
    _need(G, p, "a", "b")
    if not G.is_directed() or spec.find_edge(p["a"], p["b"]) is None:
        raise NotApplicable("needs a directed edge")
    return _yn(G.has_edge(p["a"], p["b"]))


def _ev_direction(spec, G, p):
    return EvidenceRef(nodes=[p["a"], p["b"]], edges=[(p["a"], p["b"])] if spec.find_edge(p["a"], p["b"]) else [])


# ---- registry --------------------------------------------------------------------------------
_P = Program
PROGRAMS: dict[str, Program] = {
    p.name: p
    for p in [
        # L1
        _P("count_nodes", 1, "counting", "int", _s_none, _count_nodes_solve, _ev_all_nodes),
        _P("count_edges", 1, "counting", "int", _s_none, _count_edges_solve, _ev_all_edges),
        _P("degree_of", 1, "counting", "int", _s_degree, _degree_solve, _ev_degree),
        _P("highest_degree_node", 1, "counting", "node", _s_highest, _highest_solve, _ev_everything,
           eligible=lambda s: _unique_max_degree(s.to_networkx()) is not None),
        _P("count_leaves", 1, "counting", "int", _s_none, _leaves_solve, _ev_everything),
        # L2
        _P("is_adjacent", 2, "local_structure", "bool", _s_adjacent, _adjacent_solve, _ev_pair_edge),
        _P("edge_weight", 2, "label_reading", "int", _s_weight, _weight_solve, _ev_pair_edge,
           eligible=lambda s: s.is_weighted),
        _P("neighbors_of", 2, "local_structure", "node_list", _s_neighbors, _neighbors_solve, _ev_degree),
        # L3
        _P("path_exists", 3, "global_topology", "bool", _s_path_exists, _path_exists_solve, _ev_path(None),
           eligible=lambda s: len(s.nodes) >= 4),
        _P("shortest_path_length", 3, "global_topology", "int", _s_pair_reachable, _shortest_solve, _ev_path(None)),
        _P("weighted_shortest_length", 3, "global_topology", "int", _s_pair_reachable, _wshortest_solve,
           _ev_path("weight"), eligible=lambda s: s.is_weighted),
        _P("num_components", 3, "global_topology", "int", _s_none, _components_solve, _ev_everything,
           eligible=lambda s: (not s.directed) and not nx.is_connected(s.to_networkx())),
        # L4
        _P("connected_after_removal", 4, "resilience", "bool", _s_still_connected, _still_connected_solve,
           lambda s, G, p: EvidenceRef(nodes=[p["x"]], edges=_incident(G, p["x"])), eligible=_undirected_connected),
        _P("count_bridges", 4, "resilience", "int", _s_none, _bridges_solve, _ev_all_edges,
           eligible=_undirected_connected),
        _P("count_cut_nodes", 4, "resilience", "int", _s_none, _cutnodes_solve, _ev_all_nodes,
           eligible=_undirected_connected),
        _P("path_avoiding", 4, "resilience", "bool", _s_avoiding, _avoiding_solve,
           lambda s, G, p: EvidenceRef(nodes=[p["s"], p["t"], p["x"]]), eligible=lambda s: len(s.nodes) >= 4),
        _P("max_flow", 4, "flow", "int", _s_flow, _flow_solve,
           lambda s, G, p: EvidenceRef(nodes=[p["s"], p["t"]], edges=[(e.u, e.v) for e in s.edges]),
           eligible=lambda s: s.has_capacity),
        # L5
        _P("edges_cross", 5, "visual_adversarial", "bool", _s_edges_cross, _edges_cross_solve, _ev_edges_cross,
           eligible=_has_positions),
        _P("count_crossings", 5, "visual_adversarial", "int", _s_count_crossings, _crossings_solve, _ev_all_edges,
           eligible=_has_positions),
        _P("edge_direction", 5, "visual_adversarial", "bool", _s_direction, _direction_solve, _ev_direction,
           eligible=lambda s: s.directed),
    ]
}


def get_program(name: str) -> Program:
    return PROGRAMS[name]


def programs_for_level(level: int) -> list[Program]:
    return [p for p in PROGRAMS.values() if p.level == level]


def eligible_programs(spec: SceneSpec, level: int) -> list[Program]:
    return [p for p in programs_for_level(level) if p.eligible(spec)]


def answer_for(spec: SceneSpec, name: str, params: dict[str, Any]) -> str:
    """Compute the canonical answer for (program, params) on this scene. Raises NotApplicable."""
    return PROGRAMS[name].solve(spec, spec.to_networkx(), params)


def evidence_for(spec: SceneSpec, name: str, params: dict[str, Any]) -> EvidenceRef:
    return PROGRAMS[name].evidence(spec, spec.to_networkx(), params)
