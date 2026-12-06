"""Fill templates, compute answers and attach evidence (Task 2), then build whole datasets."""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from twinfactory.scene.generator import GenConfig, generate
from twinfactory.schemas import QAItem, SceneSpec, TwinPair
from twinfactory.tasks.paraphrase import pick_variant
from twinfactory.tasks.probe import make_probe_item
from twinfactory.tasks.programs import (
    ANSWER_HINTS, NotApplicable, Program, eligible_programs, evidence_for, get_program,
)
from twinfactory.tasks.twins import make_twin
from twinfactory.utils.io import load_yaml, write_jsonl
from twinfactory.utils.seeding import derive_seed, rng_for

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


class TaskMix(BaseModel):
    per_scene: dict[int, int] = Field(default_factory=lambda: {1: 2, 2: 2, 3: 2, 4: 2, 5: 1})
    probe_prob: float = 0.25
    twins_per_scene: int = 1


def load_task_mix(path: str | Path | None = None) -> TaskMix:
    return TaskMix.model_validate(load_yaml(path or CONFIG_DIR / "tasks.yaml"))


def load_templates(directory: str | Path | None = None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in sorted(Path(directory or TEMPLATE_DIR).glob("*.yaml")):
        for entry in load_yaml(f) or []:
            out.setdefault(entry["program"], []).extend(entry["texts"])
    return out


def render_question(spec: SceneSpec, text: str, params: dict) -> str:
    labels = spec.label_of()
    slots = {k: labels[v] for k, v in params.items() if isinstance(v, str) and v in labels}
    return text.format(**slots)


def build_item(spec: SceneSpec, prog: Program, params: dict, question: str, index: int) -> QAItem:
    from twinfactory.tasks.programs import answer_for

    return QAItem(
        item_id=f"{spec.scene_id}-q{index:02d}",
        scene_id=spec.scene_id,
        level=prog.level,
        task_type=prog.name,
        capability=prog.capability,
        question=question,
        answer=answer_for(spec, prog.name, params),
        answer_type=prog.answer_type,  # type: ignore[arg-type]
        params=params,
        evidence=evidence_for(spec, prog.name, params),
        meta={"answer_hint": ANSWER_HINTS[prog.answer_type], **{k: spec.knobs[k] for k in ("difficulty", "n_nodes", "n_edges") if k in spec.knobs}},
    )


def generate_items(spec: SceneSpec, mix: TaskMix | None = None,
                   templates: dict[str, list[str]] | None = None,
                   balance: "ItemBalancer | None" = None) -> list[QAItem]:
    """All questions for one scene. Deterministic given the spec (and `balance`, if given).

    `balance` is a running ItemBalancer shared across the dataset; when supplied, answer priors are
    kept flat per task type (see ItemBalancer).
    """
    mix = mix or load_task_mix()
    templates = templates or load_templates()
    rng = rng_for(spec.seed, "items")
    G = spec.to_networkx()
    items: list[QAItem] = []
    seen: set[str] = set()
    for level in sorted(mix.per_scene):
        want = mix.per_scene[level]
        progs = [p for p in eligible_programs(spec, level) if p.name in templates]
        made, attempts = 0, 0
        while made < want and progs and attempts < 10 * want:
            attempts += 1
            prog = rng.choice(progs)
            if prog.answer_type == "bool" and balance is not None:
                params = prog.sample(spec, G, rng, want_yes=balance.want_yes(prog.name))
            else:
                params = prog.sample(spec, G, rng)
            if params is None:
                continue
            key = prog.name + json.dumps(params, sort_keys=True)
            if key in seen:
                continue
            try:
                question = render_question(spec, pick_variant(templates[prog.name], rng), params)
                item = build_item(spec, prog, params, question, len(items))
            except NotApplicable:
                continue
            if balance is not None and not balance.accepts(prog.name, item.answer, item.answer_type):
                continue
            seen.add(key)
            items.append(item)
            if balance is not None:
                balance.record(prog.name, item.answer, item.answer_type)
            made += 1
    if rng.random() < mix.probe_prob and spec.edges:
        items.append(make_probe_item(spec))
    return items


class ItemBalancer:
    """Keeps answer priors flat PER TASK TYPE (a global yes/no balance can hide per-task skew).

    * yes/no programs: each sampler is steered to the polarity that is currently rarer for that
      program; if that polarity is impossible in the scene the item is skipped (never flipped).
    * other programs: an item is skipped when its answer would make one value more than `cap` of
      that program's items so far (after a short warm-up).
    """

    def __init__(self, cap: float = 0.40, warmup: int = 5):
        self.cap, self.warmup = cap, warmup
        self.polarity: dict[str, Counter] = defaultdict(Counter)
        self.answers: dict[str, Counter] = defaultdict(Counter)

    def want_yes(self, program: str) -> bool:
        c = self.polarity[program]
        return c["yes"] <= c["no"]

    def accepts(self, program: str, answer: str, answer_type: str) -> bool:
        if answer_type == "bool":
            return True
        c = self.answers[program]
        total = sum(c.values())
        return total < self.warmup or (c[answer] + 1) / (total + 1) <= self.cap

    def record(self, program: str, answer: str, answer_type: str) -> None:
        (self.polarity if answer_type == "bool" else self.answers)[program][answer] += 1


@dataclass
class Dataset:
    scenes: list[SceneSpec] = field(default_factory=list)       # base + twin scenes
    items: list[QAItem] = field(default_factory=list)           # base + twin items
    pairs: list[TwinPair] = field(default_factory=list)


def generate_dataset(n_scenes: int, cfg: GenConfig, base_seed: int = 0, mix: TaskMix | None = None,
                     templates: dict[str, list[str]] | None = None,
                     positions_fn: Callable[[SceneSpec], dict] | None = None) -> Dataset:
    """Scenes -> questions -> twins. `positions_fn` (from the renderer/layout owner) fills
    spec.positions; without it the level-5 crossing tasks are simply skipped."""
    mix = mix or load_task_mix()
    templates = templates or load_templates()
    ds = Dataset()
    balance = ItemBalancer()
    for i in range(n_scenes):
        spec = generate(cfg, derive_seed(base_seed, "scene", i))
        if positions_fn is not None:
            spec = spec.model_copy(update={"positions": positions_fn(spec)})
        items = generate_items(spec, mix, templates, balance)
        ds.scenes.append(spec)
        ds.items.extend(items)
        rng = rng_for(spec.seed, "twins")
        pool = [it for it in items if it.task_type != "edge_list"]
        rng.shuffle(pool)
        made = 0
        for it in pool:
            if made >= mix.twins_per_scene:
                break
            res = make_twin(spec, it, rng)
            if res is None:
                continue
            twin_spec, twin_item, pair = res
            ds.scenes.append(twin_spec)
            ds.items.append(twin_item)
            ds.pairs.append(pair)
            made += 1
    return ds


def write_dataset(ds: Dataset, out_dir: str | Path) -> dict[str, int]:
    out = Path(out_dir)
    return {
        "scenes": write_jsonl(out / "scenes.jsonl", ds.scenes),
        "items": write_jsonl(out / "items.jsonl", ds.items),
        "twins": write_jsonl(out / "twins.jsonl", ds.pairs),
    }
