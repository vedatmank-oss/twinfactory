"""Independent second implementation of every answer (validation gate, Task 4).

Deliberately shares NO code with tasks/programs.py and does not use networkx: plain BFS,
Dijkstra on a heap, union-find, brute-force removal tests for bridges and cut nodes,
Edmonds-Karp on a residual dict, and a parametric segment-intersection test. If it disagrees
with the answer engine, one of the two has a bug and the item is rejected.
"""
from __future__ import annotations

import heapq
import json
from collections import deque
from typing import Callable

from twinfactory.schemas import QAItem, SceneSpec
from twinfactory.validate.common import GateResult

GATE = "redundant_solver"


class IndependentSolverError(Exception):
    """The independent solver could not produce an answer for this item."""


class _View:
    def __init__(self, spec: SceneSpec):
        self.spec = spec
        self.ids = [n.id for n in spec.nodes]
        self.label = {n.id: n.label for n in spec.nodes}
        self.directed = spec.directed
        self.edges = [(e.u, e.v) for e in spec.edges]
        self.weight = {frozenset((e.u, e.v)): e.weight for e in spec.edges}
        self.cap = {frozenset((e.u, e.v)): e.capacity for e in spec.edges}
        self.und: dict[str, set[str]] = {i: set() for i in self.ids}
        self.out: dict[str, set[str]] = {i: set() for i in self.ids}
        for u, v in self.edges:
            self.und[u].add(v)
            self.und[v].add(u)
            self.out[u].add(v)
            if not self.directed:
                self.out[v].add(u)

    def degree(self, x: str) -> int:
        return sum(1 for u, v in self.edges if x in (u, v))


def _reach(adj: dict[str, set[str]], src: str, banned: set[str] | None = None,
           banned_edge: frozenset | None = None) -> dict[str, int]:
    banned = banned or set()
    dist = {src: 0}
    q = deque([src])
    while q:
        a = q.popleft()
        for b in adj[a]:
            if b in banned or b in dist:
                continue
            if banned_edge is not None and frozenset((a, b)) == banned_edge:
                continue
            dist[b] = dist[a] + 1
            q.append(b)
    return dist


def _connected(v: _View, banned: set[str] | None = None, banned_edge: frozenset | None = None) -> bool:
    banned = banned or set()
    nodes = [i for i in v.ids if i not in banned]
    if not nodes:
        return True
    return len(_reach(v.und, nodes[0], banned, banned_edge)) == len(nodes)


def _need(v: _View, p: dict, *keys: str) -> None:
    for k in keys:
        if p.get(k) not in v.label:
            raise IndependentSolverError(f"param {k}={p.get(k)!r} is not a node of the scene")


def _yn(b: bool) -> str:
    return "yes" if b else "no"


# ---- L1 / L2 --------------------------------------------------------------------------------
def _count_nodes(v, p): return str(len(v.ids))
def _count_edges(v, p): return str(len(v.edges))


def _degree_of(v, p):
    _need(v, p, "x")
    return str(v.degree(p["x"]))


def _highest(v, p):
    deg = {i: v.degree(i) for i in v.ids}
    top = max(deg.values())
    best = [i for i, d in deg.items() if d == top]
    if len(best) != 1:
        raise IndependentSolverError("highest degree is not unique")
    return v.label[best[0]]


def _leaves(v, p): return str(sum(1 for i in v.ids if v.degree(i) == 1))


def _adjacent(v, p):
    _need(v, p, "a", "b")
    return _yn(any({u, w} == {p["a"], p["b"]} for u, w in v.edges))


def _weight(v, p):
    _need(v, p, "a", "b")
    w = v.weight.get(frozenset((p["a"], p["b"])))
    if w is None:
        raise IndependentSolverError("no weighted edge between the nodes")
    return str(w)


def _neighbors(v, p):
    _need(v, p, "x")
    return ", ".join(sorted(v.label[n] for n in v.und[p["x"]]))


# ---- L3 -------------------------------------------------------------------------------------
def _path_exists(v, p):
    _need(v, p, "s", "t")
    return _yn(p["t"] in _reach(v.out, p["s"]))


def _shortest(v, p):
    _need(v, p, "s", "t")
    d = _reach(v.out, p["s"])
    if p["t"] not in d:
        raise IndependentSolverError("no path")
    return str(d[p["t"]])


def _wshortest(v, p):
    _need(v, p, "s", "t")
    if any(w is None for w in v.weight.values()):
        raise IndependentSolverError("scene is not weighted")
    best = {p["s"]: 0}
    heap = [(0, p["s"])]
    while heap:
        d, a = heapq.heappop(heap)
        if d > best.get(a, float("inf")):
            continue
        for b in v.out[a]:
            nd = d + v.weight[frozenset((a, b))]
            if nd < best.get(b, float("inf")):
                best[b] = nd
                heapq.heappush(heap, (nd, b))
    if p["t"] not in best:
        raise IndependentSolverError("no path")
    return str(best[p["t"]])


def _components(v, p):
    if v.directed:
        raise IndependentSolverError("undirected scenes only")
    parent = {i: i for i in v.ids}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in v.edges:
        parent[find(a)] = find(b)
    return str(len({find(i) for i in v.ids}))


# ---- L4 -------------------------------------------------------------------------------------
def _need_connected_undirected(v):
    if v.directed or not _connected(v):
        raise IndependentSolverError("needs a connected undirected scene")


def _after_removal(v, p):
    _need(v, p, "x")
    _need_connected_undirected(v)
    if len(v.ids) - 1 < 2:
        raise IndependentSolverError("too small")
    return _yn(_connected(v, banned={p["x"]}))


def _bridges(v, p):
    _need_connected_undirected(v)
    return str(sum(1 for u, w in v.edges if not _connected(v, banned_edge=frozenset((u, w)))))


def _cut_nodes(v, p):
    _need_connected_undirected(v)
    return str(sum(1 for x in v.ids if not _connected(v, banned={x})))


def _avoiding(v, p):
    _need(v, p, "s", "t", "x")
    if len({p["s"], p["t"], p["x"]}) < 3:
        raise IndependentSolverError("nodes must be distinct")
    return _yn(p["t"] in _reach(v.out, p["s"], banned={p["x"]}))


def _max_flow(v, p):
    _need(v, p, "s", "t")
    if any(c is None for c in v.cap.values()):
        raise IndependentSolverError("capacities missing")
    res: dict[str, dict[str, int]] = {i: {} for i in v.ids}
    for u, w in v.edges:
        c = v.cap[frozenset((u, w))]
        res[u][w] = res[u].get(w, 0) + c
        res[w].setdefault(u, 0)
        if not v.directed:
            res[w][u] += c
    s, t, flow = p["s"], p["t"], 0
    while True:
        prev = {s: None}
        q = deque([s])
        while q and t not in prev:
            a = q.popleft()
            for b, c in res[a].items():
                if c > 0 and b not in prev:
                    prev[b] = a
                    q.append(b)
        if t not in prev:
            return str(flow)
        push, b = float("inf"), t
        while prev[b] is not None:
            push = min(push, res[prev[b]][b])
            b = prev[b]
        b = t
        while prev[b] is not None:
            res[prev[b]][b] -= push
            res[b][prev[b]] += push
            b = prev[b]
        flow += push


# ---- L5 -------------------------------------------------------------------------------------
def _cross(v: _View, e1, e2) -> bool:
    pos = v.spec.positions
    if pos is None:
        raise IndependentSolverError("scene has no positions")
    (x1, y1), (x2, y2) = pos[e1[0]], pos[e1[1]]
    (x3, y3), (x4, y4) = pos[e2[0]], pos[e2[1]]
    rx, ry, sx, sy = x2 - x1, y2 - y1, x4 - x3, y4 - y3
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-12:
        return False                      # parallel or collinear: never a proper crossing
    t = ((x3 - x1) * sy - (y3 - y1) * sx) / denom
    u = ((x3 - x1) * ry - (y3 - y1) * rx) / denom
    eps = 1e-9
    return eps < t < 1 - eps and eps < u < 1 - eps


def _edges_cross(v, p):
    _need(v, p, "a", "b", "c", "d")
    return _yn(_cross(v, (p["a"], p["b"]), (p["c"], p["d"])))


def _count_crossings(v, p):
    n = 0
    for i in range(len(v.edges)):
        for j in range(i + 1, len(v.edges)):
            if not set(v.edges[i]) & set(v.edges[j]) and _cross(v, v.edges[i], v.edges[j]):
                n += 1
    return str(n)


def _direction(v, p):
    _need(v, p, "a", "b")
    if not v.directed:
        raise IndependentSolverError("scene is not directed")
    return _yn(any(u == p["a"] and w == p["b"] for u, w in v.edges))


def _edge_list(v, p):
    pairs = set()
    for u, w in v.edges:
        a, b = v.label[u], v.label[w]
        pairs.add((a, b) if v.directed else tuple(sorted((a, b))))
    return json.dumps([list(x) for x in sorted(pairs)], ensure_ascii=False)


SOLVERS: dict[str, Callable[[_View, dict], str]] = {
    "count_nodes": _count_nodes, "count_edges": _count_edges, "degree_of": _degree_of,
    "highest_degree_node": _highest, "count_leaves": _leaves,
    "is_adjacent": _adjacent, "edge_weight": _weight, "neighbors_of": _neighbors,
    "path_exists": _path_exists, "shortest_path_length": _shortest, "weighted_shortest_length": _wshortest,
    "num_components": _components,
    "connected_after_removal": _after_removal, "count_bridges": _bridges, "count_cut_nodes": _cut_nodes,
    "path_avoiding": _avoiding, "max_flow": _max_flow,
    "edges_cross": _edges_cross, "count_crossings": _count_crossings, "edge_direction": _direction,
    "edge_list": _edge_list,
}


def solve_independent(spec: SceneSpec, task_type: str, params: dict) -> str:
    if task_type not in SOLVERS:
        raise IndependentSolverError(f"no independent solver for {task_type!r}")
    return SOLVERS[task_type](_View(spec), params)


def check_item(item: QAItem, spec: SceneSpec) -> GateResult:
    try:
        got = solve_independent(spec, item.task_type, item.params)
    except IndependentSolverError as exc:
        return GateResult.fail(GATE, f"independent solver could not answer: {exc}")
    except Exception as exc:  # a crash is a disagreement too
        return GateResult.fail(GATE, f"independent solver crashed: {type(exc).__name__}: {exc}")
    if got != item.answer:
        return GateResult.fail(GATE, f"disagreement: stored {item.answer!r} vs independent {got!r}",
                               stored=item.answer, independent=got)
    return GateResult.ok(GATE)
