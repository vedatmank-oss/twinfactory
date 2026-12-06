"""M1 dataset -> rendered images with evidence boxes -> all validation gates -> report."""
import json

import networkx as nx
import pytest

from fixtures.fake_render import attach_boxes, render
from twinfactory.scene.generator import load_gen_config
from twinfactory.schemas import QAItem
from twinfactory.tasks.question_gen import generate_dataset
from twinfactory.utils.dataset import image_path_for, load_dataset_dir
from twinfactory.utils.io import read_jsonl
from twinfactory.utils.seeding import derive_seed
from twinfactory.tasks.question_gen import write_dataset
from twinfactory.validate.common import GateResult
from twinfactory.validate.pipeline import validate_dataset


def spring(spec):
    pos = nx.spring_layout(spec.to_networkx().to_undirected(), seed=derive_seed(spec.seed, "layout") % 10**6)
    return {k: (float(v[0]), float(v[1])) for k, v in pos.items()}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    ds = generate_dataset(25, load_gen_config("medium"), base_seed=17, positions_fn=spring)
    scenes = {s.scene_id: s for s in ds.scenes}
    boxes = {sid: render(sc, image_path_for(d / "images", sid)) for sid, sc in scenes.items()}
    items = [attach_boxes(it, boxes[it.scene_id]) for it in ds.items]
    return d, scenes, items, ds


def test_clean_dataset_passes_every_gate(world):
    d, scenes, items, ds = world
    rep = validate_dataset(items, scenes, images_dir=d / "images")
    assert rep.n_accepted == len(items) == rep.total, rep.rejections[:5]
    for g in ("construction", "redundant_solver", "evidence_ablation"):
        assert rep.gate_stats[g]["evaluated"] == len(items) and rep.gate_stats[g]["passed"] == len(items)
    assert rep.balance.passed
    md = rep.to_markdown()
    assert "Gate pass rates" in md and "redundant_solver" in md and "PASS" in md


def _corrupt(answer: str) -> str:
    return {"yes": "no", "no": "yes"}.get(answer) or str(int(answer) + 1)


def test_corrupted_item_is_rejected_and_its_twin_goes_with_it(world):
    d, scenes, items, ds = world
    by_id = {i.item_id: i for i in items}
    pair = next(p for p in ds.pairs if p.base_answer in ("yes", "no") or p.base_answer.isdigit())
    items = [i.model_copy(update={"answer": _corrupt(i.answer)}) if i.item_id == pair.base_item_id else i
             for i in items]
    rep = validate_dataset(items, scenes, images_dir=d / "images")
    rejected = {r["item_id"]: r for r in rep.rejections}
    assert rejected[pair.base_item_id]["gate"] == "redundant_solver"
    assert "disagreement" in rejected[pair.base_item_id]["reason"]
    assert rejected[pair.twin_item_id]["gate"] == "twin_integrity"
    assert rep.n_accepted == len(items) - 2 and set(rejected) == {pair.base_item_id, pair.twin_item_id}


def test_corrupted_twin_also_removes_its_base(world):
    d, scenes, items, ds = world
    pair = next(p for p in ds.pairs if p.twin_answer in ("yes", "no") or p.twin_answer.isdigit())
    items = [i.model_copy(update={"answer": _corrupt(i.answer)}) if i.item_id == pair.twin_item_id else i
             for i in items]
    rep = validate_dataset(items, scenes, images_dir=d / "images")
    rejected = {r["item_id"]: r["gate"] for r in rep.rejections}
    assert rejected[pair.twin_item_id] == "redundant_solver" and rejected[pair.base_item_id] == "twin_integrity"


def test_broken_evidence_boxes_are_caught(world):
    d, scenes, items, ds = world
    target = next(i for i in items if i.evidence_boxes)
    broken = target.model_copy(update={"evidence_boxes": [
        b.model_copy(update={"y": 600 - b.y - b.h}) for b in target.evidence_boxes]})
    swapped = [broken if i.item_id == target.item_id else i for i in items]
    rep = validate_dataset(swapped, scenes, images_dir=d / "images")
    assert any(r["item_id"] == target.item_id and r["gate"] == "evidence_ablation" for r in rep.rejections)


def test_extra_gates_plug_in_and_a_crashing_gate_rejects(world):
    d, scenes, items, ds = world
    small = items[:20]
    calls = []

    def m2_gate(item, scene, images_dir):
        calls.append(item.item_id)
        return GateResult.ok("render_consistency")

    def boom(item, scene, images_dir):
        raise RuntimeError("renderer exploded")
    rep = validate_dataset(small, scenes, images_dir=d / "images",
                           extra_gates=[("render_consistency", m2_gate)])
    assert len(calls) == 20 and rep.gate_stats["render_consistency"]["passed"] == 20
    rep2 = validate_dataset(small, scenes, images_dir=d / "images", extra_gates=[("legibility", boom)])
    assert rep2.n_accepted == 0 and all("gate crashed" in r["reason"] for r in rep2.rejections)


def test_without_images_ablation_is_skipped_not_failed(world):
    d, scenes, items, ds = world
    rep = validate_dataset(items, scenes, images_dir=None)
    assert rep.gate_stats["evidence_ablation"]["skipped"] == len(items) and rep.n_accepted == len(items)
    assert any("skipped" in n for n in rep.notes)


def test_missing_scene_is_a_rejection_not_a_crash(world):
    d, scenes, items, ds = world
    orphan = items[0].model_copy(update={"item_id": "orphan", "scene_id": "ghost", "twin_of": None})
    rep = validate_dataset([orphan], scenes, images_dir=d / "images")
    assert rep.n_accepted == 0 and {r["gate"] for r in rep.rejections} >= {"construction"}


def test_report_files_and_dataset_roundtrip(world, tmp_path):
    d, scenes, items, ds = world
    write_dataset(ds, tmp_path / "data")
    sc, its, pairs = load_dataset_dir(tmp_path / "data")
    assert len(its) == len(ds.items) and len(pairs) == len(ds.pairs) and set(sc) == set(scenes)
    rep = validate_dataset(its, sc, images_dir=None)
    rep.write(tmp_path / "out")
    assert len(read_jsonl(tmp_path / "out" / "accepted_items.jsonl", QAItem)) == rep.n_accepted
    assert (tmp_path / "out" / "validation_report.md").read_text().startswith("# Validation report")
    assert (tmp_path / "out" / "rejections.jsonl").exists()
