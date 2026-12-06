"""Shared data contracts. Every module codes against these models.

Conventions
-----------
* Nodes have a stable ``id`` (``n0``, ``n1``...) and a visible ``label`` (what the picture shows).
  Questions and answers always use LABELS; params and evidence use IDS.
* Canonical answer strings by ``answer_type``:
    bool       -> "yes" | "no"
    int        -> "7"
    node       -> a node label
    node_list  -> labels sorted with sorted(), joined by ", "
    edge_list  -> JSON list of [label, label] pairs, sorted (probe items only)
* ``positions`` (node id -> (x, y)) is filled by the renderer/layout owner. Twins copy it, so
  a twin image keeps every node in the same place and differs only by the mutation.
  Edges are assumed to be drawn as straight segments (needed by the crossing tasks).
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

AnswerType = Literal["bool", "int", "node", "node_list", "edge_list"]


class NodeSpec(BaseModel):
    id: str
    label: str
    kind: str = "node"


class EdgeSpec(BaseModel):
    u: str
    v: str  # for directed scenes the edge points u -> v
    weight: int | None = None
    capacity: int | None = None
    style: str = "solid"  # purely visual (skins use it); never used in questions


class SceneSpec(BaseModel):
    scene_id: str
    seed: int
    directed: bool = False
    skin: str = "plain"
    layout: str = "spring"
    nodes: list[NodeSpec]
    edges: list[EdgeSpec]
    positions: dict[str, tuple[float, float]] | None = None
    knobs: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> "SceneSpec":
        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate node ids")
        labels = [n.label for n in self.nodes]
        if len(set(labels)) != len(labels):
            raise ValueError("duplicate node labels")
        idset = set(ids)
        seen: set[frozenset[str]] = set()
        for e in self.edges:
            if e.u not in idset or e.v not in idset:
                raise ValueError(f"edge {e.u}-{e.v} references unknown node")
            if e.u == e.v:
                raise ValueError("self loops are not allowed")
            key = frozenset((e.u, e.v))
            if key in seen:
                raise ValueError(f"duplicate or antiparallel edge {e.u}-{e.v}")
            seen.add(key)
        if self.positions is not None and set(self.positions) != idset:
            raise ValueError("positions must cover exactly the node ids")
        return self

    # ---- helpers -------------------------------------------------------------------------
    def label_of(self) -> dict[str, str]:
        return {n.id: n.label for n in self.nodes}

    def id_of(self) -> dict[str, str]:
        return {n.label: n.id for n in self.nodes}

    @property
    def is_weighted(self) -> bool:
        return bool(self.edges) and all(e.weight is not None for e in self.edges)

    @property
    def has_capacity(self) -> bool:
        return bool(self.edges) and all(e.capacity is not None for e in self.edges)

    def find_edge(self, a: str, b: str) -> EdgeSpec | None:
        key = {a, b}
        for e in self.edges:
            if {e.u, e.v} == key:
                return e
        return None

    def to_networkx(self):
        import networkx as nx

        G = nx.DiGraph() if self.directed else nx.Graph()
        for n in self.nodes:
            G.add_node(n.id, label=n.label, kind=n.kind)
        for e in self.edges:
            attrs: dict[str, int] = {}
            if e.weight is not None:
                attrs["weight"] = e.weight
            if e.capacity is not None:
                attrs["capacity"] = e.capacity
            G.add_edge(e.u, e.v, **attrs)
        return G


class EvidenceRef(BaseModel):
    """What in the scene a question depends on (ids). The renderer turns it into boxes."""
    nodes: list[str] = Field(default_factory=list)
    edges: list[tuple[str, str]] = Field(default_factory=list)


class EvidenceBox(BaseModel):
    """Pixel box for the ablation test. Filled by the renderer owner."""
    ref: str
    x: float
    y: float
    w: float
    h: float


class QAItem(BaseModel):
    item_id: str
    scene_id: str
    level: int = Field(ge=1, le=5)
    task_type: str
    capability: str
    question: str
    answer: str
    answer_type: AnswerType
    params: dict[str, Any] = Field(default_factory=dict)
    evidence: EvidenceRef = Field(default_factory=EvidenceRef)
    evidence_boxes: list[EvidenceBox] = Field(default_factory=list)
    twin_of: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class Mutation(BaseModel):
    kind: Literal["remove_edge", "add_edge", "change_weight", "flip_direction"]
    u: str
    v: str
    weight: int | None = None
    capacity: int | None = None
    style: str | None = None


class TwinPair(BaseModel):
    pair_id: str
    base_scene_id: str
    twin_scene_id: str
    base_item_id: str
    twin_item_id: str
    mutation: Mutation
    base_answer: str
    twin_answer: str


def edge_ref(u: str, v: str) -> str:
    """Convention for EvidenceBox.ref: a node box uses the node id; an edge box uses 'u-v'.
    (Matching accepts either orientation of an edge ref.)"""
    return f"{u}-{v}"


class ModelResult(BaseModel):
    """One model response for one item (written by the evaluation harness).

    correct is None when the call itself failed (see `error`); a reply that could not be
    parsed or normalised counts as correct=False, with parse_ok/format_ok recording why.
    """
    item_id: str
    model: str                          # config name of the model under test
    prompt_variant: str = "direct"
    raw: str = ""
    parsed: str | None = None           # normalised answer, comparable with QAItem.answer
    correct: bool | None = None
    confidence: float | None = None
    parse_ok: bool | None = None        # a JSON object with an "answer" key was found
    format_ok: bool | None = None       # the answer could be normalised for its answer_type
    error: str | None = None
    finish_reason: str | None = None    # "length"/"max_tokens" => truncated reply
    cached: bool = False
    latency_s: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None       # list-price cost of the call (also set on cache hits)
    metrics: dict[str, Any] = Field(default_factory=dict)  # probe f1, links_f1, attempts, ...
