"""Independent plain-Python graph solvers to cross-check NetworkX ground truth.

Intentionally avoids importing ``networkx`` so any discrepancy between the
primary answer engine and basic graph algorithms is caught immediately.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from typing import Any, Callable

from pydantic import BaseModel, Field


class EdgeSpec(BaseModel):
    """Minimal edge representation for redundant graph solving."""

    u: str
    v: str
    weight: float = 1.0
    capacity: float = 1.0


class GraphSpec(BaseModel):
    """Minimal graph representation independent of NetworkX."""

    nodes: list[str]
    edges: list[EdgeSpec] = Field(default_factory=list)
    directed: bool = False


class SolverCheckResult(BaseModel):
    """Result of comparing the redundant solver against a reference answer."""

    passed: bool
    task_type: str
    solver_answer: Any = None
    expected_answer: Any = None
    reason: str | None = None


def coerce_graph(graph: GraphSpec | dict[str, Any]) -> GraphSpec:
    """Convert a raw dict or GraphSpec-like object into a validated ``GraphSpec``."""
    if isinstance(graph, GraphSpec):
        return graph
    if isinstance(graph, dict):
        return GraphSpec.model_validate(graph)
    return GraphSpec(
        nodes=list(getattr(graph, "nodes")),
        edges=[
            EdgeSpec(
                u=getattr(e, "u", e["u"]) if not isinstance(e, tuple) else e[0],
                v=getattr(e, "v", e["v"]) if not isinstance(e, tuple) else e[1],
                weight=float(getattr(e, "weight", 1.0) if not isinstance(e, (dict, tuple)) else (e.get("weight", 1.0) if isinstance(e, dict) else 1.0)),
                capacity=float(getattr(e, "capacity", 1.0) if not isinstance(e, (dict, tuple)) else (e.get("capacity", 1.0) if isinstance(e, dict) else 1.0)),
            )
            for e in getattr(graph, "edges")
        ],
        directed=bool(getattr(graph, "directed", False)),
    )


def _build_adjacency(
    graph: GraphSpec,
    *,
    force_undirected: bool = False,
) -> dict[str, list[tuple[str, EdgeSpec]]]:
    """Build adjacency lists keyed by node label."""
    adj: dict[str, list[tuple[str, EdgeSpec]]] = {node: [] for node in graph.nodes}
    undirected = force_undirected or not graph.directed
    for edge in graph.edges:
        adj.setdefault(edge.u, []).append((edge.v, edge))
        if undirected and edge.u != edge.v:
            adj.setdefault(edge.v, []).append((edge.u, edge))
    return adj


def node_count(graph: GraphSpec) -> int:
    """Return total number of nodes."""
    return len(graph.nodes)


def node_degree(graph: GraphSpec, node: str, mode: str = "total") -> int:
    """Compute degree (total, in, or out) of a node."""
    if node not in graph.nodes:
        raise ValueError(f"Unknown node {node!r}")
    if not graph.directed or mode == "total":
        out_deg = sum(1 for e in graph.edges if e.u == node)
        in_deg = sum(1 for e in graph.edges if e.v == node and e.u != node)
        if not graph.directed:
            # Self-loops contribute 2 to undirected degree in NetworkX.
            self_loops = sum(1 for e in graph.edges if e.u == node and e.v == node)
            return out_deg + in_deg + self_loops
        return sum(1 for e in graph.edges if e.u == node) + sum(1 for e in graph.edges if e.v == node)
    if mode == "out":
        return sum(1 for e in graph.edges if e.u == node)
    if mode == "in":
        return sum(1 for e in graph.edges if e.v == node)
    raise ValueError(f"Invalid degree mode {mode!r}")


def are_directly_linked(graph: GraphSpec, u: str, v: str) -> bool:
    """Return True if an edge connects ``u`` to ``v`` (respecting directedness)."""
    for edge in graph.edges:
        if edge.u == u and edge.v == v:
            return True
        if not graph.directed and edge.u == v and edge.v == u:
            return True
    return False


def edge_weight(graph: GraphSpec, u: str, v: str) -> float | None:
    """Return minimum edge weight between ``u`` and ``v``, or None if absent."""
    matches = [
        edge.weight
        for edge in graph.edges
        if (edge.u == u and edge.v == v) or (not graph.directed and edge.u == v and edge.v == u)
    ]
    return min(matches) if matches else None


def shortest_path_length(
    graph: GraphSpec,
    source: str,
    target: str,
    *,
    weighted: bool = False,
) -> int | float | None:
    """Compute shortest path length via BFS (unweighted) or Dijkstra (weighted)."""
    if source not in graph.nodes or target not in graph.nodes:
        raise ValueError(f"Unknown node in shortest_path_length: {source!r}, {target!r}")
    if source == target:
        return 0.0 if weighted else 0

    adj = _build_adjacency(graph)
    if not weighted:
        visited = {source}
        queue: deque[tuple[str, int]] = deque([(source, 0)])
        while queue:
            curr, dist = queue.popleft()
            for nbr, _ in adj[curr]:
                if nbr == target:
                    return dist + 1
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, dist + 1))
        return None

    dist_map: dict[str, float] = {source: 0.0}
    heap: list[tuple[float, str]] = [(0.0, source)]
    while heap:
        curr_d, curr = heapq.heappop(heap)
        if curr == target:
            return curr_d
        if curr_d > dist_map.get(curr, math.inf):
            continue
        for nbr, edge in adj[curr]:
            if edge.weight < 0:
                raise ValueError("Dijkstra requires non-negative edge weights")
            nd = curr_d + edge.weight
            if nd < dist_map.get(nbr, math.inf):
                dist_map[nbr] = nd
                heapq.heappush(heap, (nd, nbr))
    return None


class _UnionFind:
    """Disjoint-set structure with path compression and union by rank."""

    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def connected_components_count(graph: GraphSpec) -> int:
    """Count connected components (weakly connected for directed graphs) via Union-Find."""
    if not graph.nodes:
        return 0
    uf = _UnionFind(graph.nodes)
    for edge in graph.edges:
        uf.union(edge.u, edge.v)
    return len({uf.find(node) for node in graph.nodes})


def is_connected_after_node_removal(graph: GraphSpec, removed_node: str) -> bool:
    """Check if remaining nodes form a single connected component after removing one node."""
    if removed_node not in graph.nodes:
        raise ValueError(f"Unknown node {removed_node!r}")
    remaining = [n for n in graph.nodes if n != removed_node]
    if len(remaining) <= 1:
        return True
    sub = GraphSpec(
        nodes=remaining,
        edges=[e for e in graph.edges if e.u != removed_node and e.v != removed_node],
        directed=graph.directed,
    )
    return connected_components_count(sub) == 1


def find_bridges(graph: GraphSpec) -> list[tuple[str, str]]:
    """Find all bridge edges in an undirected view using Tarjan's DFS algorithm."""
    if graph.directed:
        raise ValueError("Bridges are defined for undirected graphs")

    # Parallel edges between the same endpoints prevent either from being a bridge.
    adj: dict[str, list[tuple[str, int]]] = {n: [] for n in graph.nodes}
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    for idx, edge in enumerate(graph.edges):
        if edge.u == edge.v:
            continue
        pair = (edge.u, edge.v) if edge.u <= edge.v else (edge.v, edge.u)
        pair_counts[pair] += 1
        adj[edge.u].append((edge.v, idx))
        adj[edge.v].append((edge.u, idx))

    disc: dict[str, int] = {}
    low: dict[str, int] = {}
    timer = 0
    bridges: set[tuple[str, str]] = set()

    def dfs(u: str, parent_edge_idx: int) -> None:
        nonlocal timer
        timer += 1
        disc[u] = low[u] = timer
        for v, edge_idx in adj[u]:
            if edge_idx == parent_edge_idx:
                continue
            if v not in disc:
                dfs(v, edge_idx)
                low[u] = min(low[u], low[v])
                if low[v] > disc[u]:
                    pair = (u, v) if u <= v else (v, u)
                    if pair_counts[pair] == 1:
                        bridges.add(pair)
            else:
                low[u] = min(low[u], disc[v])

    for node in graph.nodes:
        if node not in disc:
            dfs(node, -1)

    return sorted(bridges)


def is_bridge(graph: GraphSpec, u: str, v: str) -> bool:
    """Return True if edge ``(u, v)`` is a bridge."""
    pair = (u, v) if u <= v else (v, u)
    return pair in set(find_bridges(graph))


def max_flow(graph: GraphSpec, source: str, target: str) -> float:
    """Compute max s-t flow via plain-Python Edmonds-Karp (BFS augmenting paths)."""
    if source not in graph.nodes or target not in graph.nodes:
        raise ValueError(f"Unknown node in max_flow: {source!r}, {target!r}")
    if source == target:
        raise ValueError("Source and target must be distinct for max_flow")

    capacity: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for edge in graph.edges:
        if edge.u == edge.v or edge.capacity <= 0:
            continue
        capacity[edge.u][edge.v] += edge.capacity
        if not graph.directed:
            capacity[edge.v][edge.u] += edge.capacity

    total_flow = 0.0
    while True:
        parent: dict[str, str | None] = {source: None}
        queue: deque[str] = deque([source])
        while queue and target not in parent:
            curr = queue.popleft()
            for nbr, cap in capacity[curr].items():
                if nbr not in parent and cap > 1e-12:
                    parent[nbr] = curr
                    queue.append(nbr)
        if target not in parent:
            break

        bottleneck = math.inf
        v = target
        while v != source:
            u = parent[v]
            assert u is not None
            bottleneck = min(bottleneck, capacity[u][v])
            v = u

        v = target
        while v != source:
            u = parent[v]
            assert u is not None
            capacity[u][v] -= bottleneck
            capacity[v][u] += bottleneck
            v = u
        total_flow += bottleneck

    return total_flow


_TASK_DISPATCH: dict[str, Callable[[GraphSpec, dict[str, Any]], Any]] = {
    "node_count": lambda g, p: node_count(g),
    "node_degree": lambda g, p: node_degree(g, p["node"], mode=p.get("mode", "total")),
    "are_directly_linked": lambda g, p: are_directly_linked(g, p["u"], p["v"]),
    "edge_weight": lambda g, p: edge_weight(g, p["u"], p["v"]),
    "shortest_path_length": lambda g, p: shortest_path_length(
        g, p["source"], p["target"], weighted=bool(p.get("weighted", False))
    ),
    "connected_components": lambda g, p: connected_components_count(g),
    "connected_after_node_removal": lambda g, p: is_connected_after_node_removal(g, p["node"]),
    "bridge_count": lambda g, p: len(find_bridges(g)),
    "is_bridge": lambda g, p: is_bridge(g, p["u"], p["v"]),
    "max_flow": lambda g, p: max_flow(g, p["source"], p["target"]),
}


def solve_question(
    graph: GraphSpec | dict[str, Any],
    task_type: str,
    params: dict[str, Any] | None = None,
) -> Any:
    """Solve a supported L1–L4 question independently without NetworkX."""
    if task_type not in _TASK_DISPATCH:
        available = ", ".join(sorted(_TASK_DISPATCH))
        raise ValueError(f"Unsupported task_type {task_type!r}. Available: {available}")
    spec = coerce_graph(graph)
    return _TASK_DISPATCH[task_type](spec, params or {})


def validate_against_reference(
    graph: GraphSpec | dict[str, Any],
    task_type: str,
    params: dict[str, Any] | None,
    expected_answer: Any,
    *,
    float_tol: float = 1e-4,
) -> SolverCheckResult:
    """Compare plain-Python solver output against a NetworkX/spec ground-truth answer."""
    try:
        solver_answer = solve_question(graph, task_type, params)
    except Exception as exc:
        return SolverCheckResult(
            passed=False,
            task_type=task_type,
            solver_answer=None,
            expected_answer=expected_answer,
            reason=f"solver_error:{exc}",
        )

    if isinstance(expected_answer, float) or isinstance(solver_answer, float):
        if expected_answer is None or solver_answer is None:
            matched = expected_answer is solver_answer
        else:
            matched = math.isclose(float(solver_answer), float(expected_answer), rel_tol=0.0, abs_tol=float_tol)
    else:
        matched = solver_answer == expected_answer

    return SolverCheckResult(
        passed=matched,
        task_type=task_type,
        solver_answer=solver_answer,
        expected_answer=expected_answer,
        reason=None if matched else "redundant_solver_mismatch",
    )
