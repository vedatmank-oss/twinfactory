"""Seeded generation of valid, drawable graph specs (Task 1).

generate(cfg, seed) is a pure function of its arguments: same inputs -> identical SceneSpec.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import networkx as nx
from pydantic import BaseModel, Field

from twinfactory.schemas import EdgeSpec, NodeSpec, SceneSpec
from twinfactory.utils.io import load_yaml
from twinfactory.utils.seeding import derive_seed, rng_for

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "difficulty"

GRAPH_MODELS = ("tree_plus", "gnp", "ws", "ba", "grid")

# skin -> [(kind, label prefix, weight)]
SKINS: dict[str, list[tuple[str, str, float]]] = {
    "plain": [("node", "", 1.0)],
    "power_grid": [("substation", "SUB-", 0.7), ("generator", "GEN-", 0.15), ("load", "LD-", 0.15)],
    "it_topology": [("router", "RTR-", 0.3), ("switch", "SW-", 0.4), ("server", "SRV-", 0.3)],
    "supply_chain": [
        ("supplier", "SUP-", 0.3), ("factory", "FAC-", 0.25),
        ("warehouse", "WH-", 0.25), ("store", "STR-", 0.2),
    ],
}
EDGE_STYLES: dict[str, list[str]] = {
    "plain": ["solid"],
    "power_grid": ["hv", "lv"],
    "it_topology": ["fiber", "copper"],
    "supply_chain": ["road", "rail", "sea"],
}


class GenConfig(BaseModel):
    name: str = "custom"
    n_nodes: tuple[int, int] = (6, 10)
    avg_degree: tuple[float, float] = (2.0, 3.0)
    models: list[str] = Field(default_factory=lambda: ["tree_plus", "gnp", "ws", "ba"])
    directed_prob: float = 0.0
    weighted_prob: float = 0.0
    capacity_prob: float = 0.0
    connected_prob: float = 1.0
    max_edges: int = 30
    skins: list[str] = Field(default_factory=lambda: ["plain"])
    layouts: list[str] = Field(default_factory=lambda: ["spring"])  # consumed by the renderer
    weight_range: tuple[int, int] = (1, 9)
    capacity_range: tuple[int, int] = (1, 9)


def load_gen_config(name_or_path: str | Path) -> GenConfig:
    """Load a difficulty preset by name (easy/medium/hard) or by YAML path."""
    p = Path(name_or_path)
    if not p.exists():
        p = CONFIG_DIR / f"{name_or_path}.yaml"
    return GenConfig.model_validate(load_yaml(p))


# ---- graph construction -------------------------------------------------------------------
def _build_graph(model: str, n: int, avg_deg: float, rng: random.Random) -> nx.Graph:
    if model == "gnp":
        p = min(1.0, avg_deg / max(1, n - 1))
        G = nx.gnp_random_graph(n, p, seed=rng.randrange(2**31))
    elif model == "ba":
        m = max(1, min(n - 1, round(avg_deg / 2)))
        G = nx.barabasi_albert_graph(n, m, seed=rng.randrange(2**31))
    elif model == "ws":
        k = max(2, 2 * round(avg_deg / 2))
        while k >= n:
            k -= 2
        k = max(2, k)
        G = nx.watts_strogatz_graph(n, k, 0.2, seed=rng.randrange(2**31))
    elif model == "grid":
        rows = max(2, round(math.sqrt(n)))
        cols = max(2, n // rows)
        G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(rows, cols))
    elif model == "tree_plus":
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for i in range(1, n):
            G.add_edge(i, rng.randrange(i))
        target = min(max(n - 1, round(n * avg_deg / 2)), n * (n - 1) // 2)
        tries = 0
        while G.number_of_edges() < target and tries < 20 * n:
            u, v = rng.sample(range(n), 2)
            G.add_edge(u, v)
            tries += 1
    else:
        raise ValueError(f"unknown graph model {model!r}")
    if G.number_of_edges() == 0:
        u, v = rng.sample(sorted(G.nodes()), 2)
        G.add_edge(u, v)
    return G


def _build_disconnected(model: str, n: int, avg_deg: float, rng: random.Random) -> nx.Graph:
    """Union of 2-3 internally connected parts, so the result is guaranteed disconnected."""
    k = 3 if n >= 9 and rng.random() < 0.4 else 2
    sizes = [2] * k
    for _ in range(n - 2 * k):
        sizes[rng.randrange(k)] += 1
    part_model = "tree_plus" if model == "grid" else model
    G = nx.Graph()
    offset = 0
    for size in sizes:
        part = _connect(_build_graph(part_model, size, avg_deg, rng), rng)
        G.add_edges_from((u + offset, v + offset) for u, v in part.edges())
        G.add_nodes_from(range(offset, offset + size))
        offset += size
    return G


def _connect(G: nx.Graph, rng: random.Random) -> nx.Graph:
    comps = sorted((sorted(c) for c in nx.connected_components(G)), key=lambda c: c[0])
    for prev, cur in zip(comps, comps[1:]):
        G.add_edge(rng.choice(prev), rng.choice(cur))
    return G


def _cap_edges(G: nx.Graph, max_edges: int, rng: random.Random, keep_connected: bool) -> nx.Graph:
    while G.number_of_edges() > max_edges:
        edges = sorted(tuple(sorted(e)) for e in G.edges())
        rng.shuffle(edges)
        if keep_connected:
            bridges = {frozenset(b) for b in nx.bridges(G)}
            edges = [e for e in edges if frozenset(e) not in bridges]
            if not edges:
                break
        G.remove_edge(*edges[0])
    return G


def _letters(i: int) -> str:
    if i < 26:
        return chr(65 + i)
    return chr(65 + i // 26 - 1) + chr(65 + i % 26)


def _assign_labels(skin: str, n: int, rng: random.Random) -> tuple[list[str], list[str]]:
    if skin == "plain":
        labels = [_letters(i) for i in range(n)]
        rng.shuffle(labels)
        return labels, ["node"] * n
    pool = SKINS[skin]
    picks = rng.choices(pool, weights=[w for _, _, w in pool], k=n)
    counts: dict[str, int] = {}
    for kind, _, _ in picks:
        counts[kind] = counts.get(kind, 0) + 1
    numbers = {k: rng.sample(range(1, c + 1), c) for k, c in counts.items()}
    labels, kinds = [], []
    for kind, prefix, _ in picks:
        labels.append(f"{prefix}{numbers[kind].pop()}")
        kinds.append(kind)
    return labels, kinds


# ---- public API ---------------------------------------------------------------------------
def generate(cfg: GenConfig, seed: int) -> SceneSpec:
    rng = rng_for(seed, "scene")
    lo, hi = cfg.n_nodes
    n = rng.randint(max(4, lo), max(4, hi))
    avg_deg = rng.uniform(*cfg.avg_degree)
    model = rng.choice(cfg.models)
    directed = rng.random() < cfg.directed_prob
    weighted = rng.random() < cfg.weighted_prob
    capacities = rng.random() < cfg.capacity_prob
    if weighted and capacities:
        # A link carries at most ONE number in the picture. Weight questions say "the weight shown
        # on the link" and flow questions say "each link shows its capacity"; two unlabelled
        # numbers on one link would make both unanswerable from the image.
        if rng.random() < 0.5:
            weighted = False
        else:
            capacities = False
    connected = rng.random() < cfg.connected_prob
    skin = rng.choice(cfg.skins)
    layout = rng.choice(cfg.layouts)

    if connected:
        G = _connect(_build_graph(model, n, avg_deg, rng), rng)
    else:
        G = _build_disconnected(model, n, avg_deg, rng)
    G = _cap_edges(G, cfg.max_edges, rng, keep_connected=connected)

    order = list(G.nodes())
    rng.shuffle(order)
    index = {old: i for i, old in enumerate(order)}
    N = len(order)
    labels, kinds = _assign_labels(skin, N, rng)
    nodes = [NodeSpec(id=f"n{i}", label=labels[i], kind=kinds[i]) for i in range(N)]

    pairs = sorted((min(index[u], index[v]), max(index[u], index[v])) for u, v in G.edges())
    edges: list[EdgeSpec] = []
    for i, j in pairs:
        if directed and rng.random() < 0.5:
            i, j = j, i
        edges.append(
            EdgeSpec(
                u=f"n{i}", v=f"n{j}",
                weight=rng.randint(*cfg.weight_range) if weighted else None,
                capacity=rng.randint(*cfg.capacity_range) if capacities else None,
                style=rng.choice(EDGE_STYLES[skin]),
            )
        )

    knobs = {
        "difficulty": cfg.name, "model": model, "n_nodes": N, "n_edges": len(edges),
        "avg_degree": round(2 * len(edges) / N, 2), "density": round(nx.density(G), 3),
        "weighted": weighted, "capacities": capacities, "connected": nx.is_connected(G),
    }
    return SceneSpec(
        scene_id=f"sc{seed}", seed=seed, directed=directed, skin=skin, layout=layout,
        nodes=nodes, edges=edges, knobs=knobs,
    )


def generate_many(cfg: GenConfig, n: int, base_seed: int = 0) -> list[SceneSpec]:
    return [generate(cfg, derive_seed(base_seed, "scene", i)) for i in range(n)]
