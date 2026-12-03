"""Unit tests for redundant plain-Python graph solvers and balance checks."""

from __future__ import annotations

import random
import unittest

import networkx as nx

from twinfactory.validate.balance import check_balance, select_balanced_indices
from twinfactory.validate.redundant_solver import (
    EdgeSpec,
    GraphSpec,
    are_directly_linked,
    connected_components_count,
    edge_weight,
    find_bridges,
    is_bridge,
    is_connected_after_node_removal,
    max_flow,
    node_count,
    node_degree,
    shortest_path_length,
    solve_question,
    validate_against_reference,
)


def _to_nx(spec: GraphSpec) -> nx.Graph:
    """Convert GraphSpec into a NetworkX Graph/DiGraph/MultiGraph for cross-checking."""
    # Detect parallel edges on the same unordered/ordered pair.
    seen: set[tuple[str, str]] = set()
    has_parallel = False
    for e in spec.edges:
        key = (e.u, e.v) if spec.directed else tuple(sorted((e.u, e.v)))  # type: ignore[assignment]
        if key in seen:
            has_parallel = True
            break
        seen.add(key)

    if has_parallel:
        g: nx.Graph = nx.MultiDiGraph() if spec.directed else nx.MultiGraph()
    else:
        g = nx.DiGraph() if spec.directed else nx.Graph()

    g.add_nodes_from(spec.nodes)
    for e in spec.edges:
        g.add_edge(e.u, e.v, weight=e.weight, capacity=e.capacity)
    return g


class TestRedundantSolverVsNetworkX(unittest.TestCase):
    def test_handcrafted_undirected_with_bridge_and_parallel_edges(self) -> None:
        # Triangle A-B-C, bridge C-D, parallel edges D-E (NOT a bridge), isolated F.
        spec = GraphSpec(
            nodes=["A", "B", "C", "D", "E", "F"],
            edges=[
                EdgeSpec(u="A", v="B", weight=2.0, capacity=5.0),
                EdgeSpec(u="B", v="C", weight=3.0, capacity=4.0),
                EdgeSpec(u="A", v="C", weight=10.0, capacity=2.0),
                EdgeSpec(u="C", v="D", weight=1.0, capacity=6.0),
                EdgeSpec(u="D", v="E", weight=4.0, capacity=3.0),
                EdgeSpec(u="D", v="E", weight=2.0, capacity=2.0),
            ],
            directed=False,
        )
        self.assertEqual(node_count(spec), 6)
        self.assertEqual(node_degree(spec, "D"), 3)
        self.assertTrue(are_directly_linked(spec, "C", "A"))
        self.assertFalse(are_directly_linked(spec, "A", "D"))
        self.assertEqual(edge_weight(spec, "D", "E"), 2.0)
        self.assertEqual(shortest_path_length(spec, "A", "E", weighted=False), 3)
        self.assertEqual(shortest_path_length(spec, "A", "E", weighted=True), 8.0)
        self.assertIsNone(shortest_path_length(spec, "A", "F", weighted=False))
        self.assertEqual(connected_components_count(spec), 2)
        self.assertEqual(find_bridges(spec), [("C", "D")])
        self.assertTrue(is_bridge(spec, "D", "C"))
        self.assertFalse(is_bridge(spec, "D", "E"))
        # Max flow A -> D: path A-B-C (min 4) + path A-C (2) = 6, bottleneck C-D = 6.
        self.assertAlmostEqual(max_flow(spec, "A", "D"), 6.0)
        # Max flow D -> E sums parallel edges: 3 + 2 = 5.
        self.assertAlmostEqual(max_flow(spec, "D", "E"), 5.0)

        # Removing isolated F leaves A-E connected; removing C disconnects A-B from D-E.
        spec_no_f = GraphSpec(nodes=["A", "B", "C", "D", "E"], edges=spec.edges, directed=False)
        self.assertTrue(is_connected_after_node_removal(spec_no_f, "A"))
        self.assertFalse(is_connected_after_node_removal(spec_no_f, "C"))

    def test_randomized_undirected_matches_networkx(self) -> None:
        rng = random.Random(1234)
        for trial in range(25):
            n = rng.randint(4, 10)
            nodes = [f"N{i}" for i in range(n)]
            edges: list[EdgeSpec] = []
            for i in range(n):
                for j in range(i + 1, n):
                    if rng.random() < 0.35:
                        edges.append(
                            EdgeSpec(
                                u=nodes[i],
                                v=nodes[j],
                                weight=float(rng.randint(1, 9)),
                                capacity=float(rng.randint(1, 10)),
                            )
                        )
            spec = GraphSpec(nodes=nodes, edges=edges, directed=False)
            g = _to_nx(spec)

            self.assertEqual(node_count(spec), g.number_of_nodes(), f"trial {trial}")
            self.assertEqual(
                connected_components_count(spec),
                nx.number_connected_components(g),
                f"trial {trial}",
            )
            nx_bridges = sorted(tuple(sorted(e)) for e in nx.bridges(g))
            self.assertEqual(find_bridges(spec), nx_bridges, f"trial {trial}")

            for node in nodes:
                self.assertEqual(node_degree(spec, node), g.degree(node))
                g_sub = g.copy()
                g_sub.remove_node(node)
                nx_conn = g_sub.number_of_nodes() <= 1 or nx.is_connected(g_sub)
                self.assertEqual(is_connected_after_node_removal(spec, node), nx_conn)

            s, t = nodes[0], nodes[-1]
            try:
                nx_unweighted = nx.shortest_path_length(g, s, t)
                nx_weighted = float(nx.shortest_path_length(g, s, t, weight="weight"))
            except nx.NetworkXNoPath:
                nx_unweighted = None
                nx_weighted = None

            self.assertEqual(shortest_path_length(spec, s, t, weighted=False), nx_unweighted)
            self.assertEqual(shortest_path_length(spec, s, t, weighted=True), nx_weighted)
            self.assertAlmostEqual(max_flow(spec, s, t), float(nx.maximum_flow_value(g, s, t)))

    def test_randomized_directed_matches_networkx(self) -> None:
        rng = random.Random(5678)
        for _ in range(20):
            n = rng.randint(4, 9)
            nodes = [f"D{i}" for i in range(n)]
            edges: list[EdgeSpec] = []
            for i in range(n):
                for j in range(n):
                    if i != j and rng.random() < 0.28:
                        edges.append(
                            EdgeSpec(
                                u=nodes[i],
                                v=nodes[j],
                                weight=float(rng.randint(1, 8)),
                                capacity=float(rng.randint(1, 10)),
                            )
                        )
            spec = GraphSpec(nodes=nodes, edges=edges, directed=True)
            g = _to_nx(spec)

            for node in nodes:
                self.assertEqual(node_degree(spec, node, mode="in"), g.in_degree(node))
                self.assertEqual(node_degree(spec, node, mode="out"), g.out_degree(node))
                self.assertEqual(node_degree(spec, node, mode="total"), g.degree(node))

            self.assertEqual(
                connected_components_count(spec),
                nx.number_weakly_connected_components(g),
            )
            s, t = nodes[0], nodes[-1]
            try:
                nx_unweighted = nx.shortest_path_length(g, s, t)
                nx_weighted = float(nx.shortest_path_length(g, s, t, weight="weight"))
            except nx.NetworkXNoPath:
                nx_unweighted = None
                nx_weighted = None
            self.assertEqual(shortest_path_length(spec, s, t, weighted=False), nx_unweighted)
            self.assertEqual(shortest_path_length(spec, s, t, weighted=True), nx_weighted)
            self.assertAlmostEqual(max_flow(spec, s, t), float(nx.maximum_flow_value(g, s, t)))

    def test_validate_against_reference_detects_mismatch(self) -> None:
        spec = GraphSpec(nodes=["A", "B", "C"], edges=[EdgeSpec(u="A", v="B"), EdgeSpec(u="B", v="C")])
        ok = validate_against_reference(spec, "shortest_path_length", {"source": "A", "target": "C"}, 2)
        self.assertTrue(ok.passed)
        bad = validate_against_reference(spec, "shortest_path_length", {"source": "A", "target": "C"}, 1)
        self.assertFalse(bad.passed)
        self.assertEqual(bad.reason, "redundant_solver_mismatch")
        self.assertEqual(solve_question(spec, "bridge_count"), 2)


class TestBalanceValidator(unittest.TestCase):
    def test_detects_majority_skew_and_rebalances(self) -> None:
        items = [{"task_type": "is_bridge", "answer": True} for _ in range(9)] + [
            {"task_type": "is_bridge", "answer": False} for _ in range(3)
        ] + [{"task_type": "node_count", "answer": i} for i in range(3, 13)]

        report = check_balance(items, max_majority_fraction=0.70, min_group_size=10)
        self.assertFalse(report.all_balanced)
        self.assertFalse(report.per_task["is_bridge"].is_balanced)
        self.assertTrue(report.per_task["node_count"].is_balanced)
        self.assertAlmostEqual(report.per_task["is_bridge"].majority_fraction, 0.75)

        kept = select_balanced_indices(items, max_per_class_ratio=1.0, seed=7)
        rebalanced_items = [items[i] for i in kept]
        after = check_balance(rebalanced_items, max_majority_fraction=0.70, min_group_size=5)
        self.assertTrue(after.all_balanced)
        self.assertEqual(after.per_task["is_bridge"].counts, {"true": 3, "false": 3})


if __name__ == "__main__":
    unittest.main()
