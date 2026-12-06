import asyncio
import json

import networkx as nx
import numpy as np
import pytest
from PIL import Image

from fixtures.fake_render import attach_boxes, render
from fixtures.tiny import make_connected, make_tiny
from twinfactory.evaluate.adapters.base import Adapter, AdapterResponse
from twinfactory.evaluate.config import BlindBaselineConfig, ModelConfig
from twinfactory.scene.generator import load_gen_config
from twinfactory.schemas import EvidenceBox, EvidenceRef, ModelResult, QAItem
from twinfactory.tasks.question_gen import generate_dataset
from twinfactory.utils.seeding import derive_seed
from twinfactory.validate import blind_baseline, construction, evidence_ablation
from twinfactory.validate.balance import check_balance, majority_baselines
from twinfactory.validate.common import binom_sf


def spring(spec):
    pos = nx.spring_layout(spec.to_networkx().to_undirected(), seed=derive_seed(spec.seed, "layout") % 10**6)
    return {k: (float(v[0]), float(v[1])) for k, v in pos.items()}


def qa(i=0, task="is_adjacent", answer="yes", t="bool", twin_of=None, **kw):
    base = dict(item_id=f"i{i}", scene_id="tiny", level=2, task_type=task, capability="c",
                question="Is there a direct link between A and B?", answer=answer, answer_type=t,
                params={"a": "n0", "b": "n1"}, evidence=EvidenceRef(nodes=["n0", "n1"], edges=[("n0", "n1")]),
                twin_of=twin_of, meta={"answer_hint": "hint"})
    base.update(kw)
    return QAItem(**base)


# ---- binomial ---------------------------------------------------------------------------------
def test_binom_sf_known_values():
    assert binom_sf(8, 10, 0.5) == pytest.approx(0.0546875)
    assert binom_sf(0, 10, 0.5) == 1.0 and binom_sf(11, 10, 0.5) == 0.0
    assert binom_sf(5, 5, 0.5) == pytest.approx(1 / 32)
    assert 0 < binom_sf(600, 1000, 0.5) < 1e-8           # large n stays finite and tiny
    assert binom_sf(3, 10, 0.0) == 0.0 and binom_sf(3, 10, 1.0) == 1.0


# ---- construction ----------------------------------------------------------------------------
def test_construction_gate():
    s = make_tiny()
    assert construction.check_item(qa(), s).passed
    assert not construction.check_item(qa(), None).passed
    cases = {
        "unfilled": dict(question="Is {a} linked to B?"),
        "hint": dict(meta={}),
        "param id": dict(params={"a": "zz", "b": "n1"}),
        "not mentioned": dict(question="Is there a direct link between A and C?"),
        "evidence node": dict(evidence=EvidenceRef(nodes=["zz"])),
        "evidence edge": dict(evidence=EvidenceRef(edges=[("n0", "n5")])),
        "bool answer": dict(answer="maybe"),
        "task": dict(task_type="nope"),
        "type": dict(answer_type="int", answer="3"),     # int does not match is_adjacent (bool)
    }
    for name, kw in cases.items():
        assert not construction.check_item(qa(**kw), s).passed, name
    assert not construction.check_item(qa(task="count_nodes", t="int", answer="x", params={}), s).passed
    assert not construction.check_item(qa(task="highest_degree_node", t="node", answer="Z", params={}), s).passed
    assert not construction.check_item(qa(task="neighbors_of", t="node_list", answer="C, A", params={"x": "n1"},
                                          question="Which nodes link to B?"), s).passed   # unsorted
    assert not construction.check_item(qa(task="edges_cross", answer="no", params={}), s).passed  # needs positions


# ---- balance ---------------------------------------------------------------------------------
def test_balance_flags_skew_and_ignores_twins():
    even = [qa(i, answer="yes" if i % 2 else "no") for i in range(40)]
    assert check_balance(even).passed
    skew = [qa(i, answer="yes") for i in range(40)]
    r = check_balance(skew)
    assert not r.passed and any("yes-share" in p for p in r.problems)
    twins = [qa(100 + i, answer="no", twin_of=f"i{i}") for i in range(40)]      # twins must not count
    assert not check_balance(skew + twins).passed
    ints = [qa(i, task="count_nodes", t="int", answer="6") for i in range(30)]
    assert any("count_nodes" in p for p in check_balance(ints).problems)
    assert majority_baselines(even)["is_adjacent"] == 0.5


def test_generated_dataset_passes_balance():
    ds = generate_dataset(80, load_gen_config("medium"), base_seed=2, positions_fn=spring)
    r = check_balance(ds.items)
    assert 0.45 < r.yes_share < 0.55


# ---- evidence ablation ------------------------------------------------------------------------
@pytest.fixture()
def rendered(tmp_path):
    s = make_connected().model_copy(update={"positions": {"n0": (0, 0), "n1": (1, 0.4), "n2": (2, 0),
                                                         "n3": (3, 0.6), "n4": (4, 0)}})
    boxes = render(s, tmp_path / "conn.png")
    return s, tmp_path / "conn.png", boxes


def conn_item(**kw):
    base = dict(item_id="c0", scene_id="conn", level=2, task_type="is_adjacent", capability="c", question="q",
                answer="yes", answer_type="bool", params={"a": "n0", "b": "n1"},
                evidence=EvidenceRef(nodes=["n0", "n1"], edges=[("n0", "n1")]), meta={"answer_hint": "h"})
    base.update(kw)
    return QAItem(**base)


def test_ablation_gate_accepts_correct_boxes(rendered):
    s, path, boxes = rendered
    it = attach_boxes(conn_item(), boxes)
    r = evidence_ablation.check_item(it, s, path)
    assert r.passed, r.reason


def test_ablation_gate_catches_bad_boxes(rendered):
    s, path, boxes = rendered
    good = attach_boxes(conn_item(), boxes)
    assert not evidence_ablation.check_item(conn_item(), s, path).passed                       # no boxes at all
    miss = good.model_copy(update={"evidence_boxes": good.evidence_boxes[:-1]})
    assert "missing" in evidence_ablation.check_item(miss, s, path).reason
    # y-axis flipped: boxes land on blank canvas
    flipped = good.model_copy(update={"evidence_boxes": [
        EvidenceBox(ref=b.ref, x=b.x, y=600 - b.y - b.h, w=b.w, h=b.h) for b in good.evidence_boxes]})
    r = evidence_ablation.check_item(flipped, s, path)
    assert not r.passed and "no drawn content" in r.reason
    off = good.model_copy(update={"evidence_boxes": [
        EvidenceBox(ref=b.ref, x=b.x + 900, y=b.y, w=b.w, h=b.h) for b in good.evidence_boxes]})
    assert "outside" in evidence_ablation.check_item(off, s, path).reason
    zero = good.model_copy(update={"evidence_boxes": [
        EvidenceBox(ref=b.ref, x=b.x, y=b.y, w=0, h=b.h) for b in good.evidence_boxes]})
    assert "no area" in evidence_ablation.check_item(zero, s, path).reason
    assert "image not found" in evidence_ablation.check_item(good, s, path.parent / "x.png").reason
    huge = good.model_copy(update={"evidence_boxes": [
        EvidenceBox(ref=b.ref, x=0, y=0, w=600, h=600) for b in good.evidence_boxes]})
    assert "hides everything" in evidence_ablation.check_item(huge, s, path).reason


def test_mask_image_paints_only_the_boxes(rendered):
    s, path, boxes = rendered
    it = attach_boxes(conn_item(), boxes)
    before = np.array(Image.open(path).convert("RGB"))
    after = np.array(evidence_ablation.mask_image(Image.open(path), it.evidence_boxes, pad=0))
    changed = (before != after).any(axis=2)
    assert changed.any()
    ys, xs = np.where(changed)
    b = it.evidence_boxes
    x0 = min(bb.x for bb in b) - 1; x1 = max(bb.x + bb.w for bb in b) + 1
    y0 = min(bb.y for bb in b) - 1; y1 = max(bb.y + bb.h for bb in b) + 1
    assert xs.min() >= x0 and xs.max() <= x1 and ys.min() >= y0 and ys.max() <= y1   # nothing outside
    assert not (after[~changed] != before[~changed]).any()


def test_masked_results_analysis_flags_leaky_tasks():
    items = [qa(i, task="count_nodes", t="int", answer="6") for i in range(30)] + \
            [qa(100 + i, task="is_adjacent", answer="yes" if i % 2 else "no") for i in range(30)]
    all_right = {it.item_id: True for it in items}                      # model right even on masked images
    rep = evidence_ablation.analyze_masked_results(items, all_right)
    assert "is_adjacent" in rep.flagged_tasks
    coin = {it.item_id: (n % 2 == 0) for n, it in enumerate(items)}     # coin-flip accuracy
    assert not evidence_ablation.analyze_masked_results(items, coin).flagged_tasks


def test_write_masked_images(rendered, tmp_path):
    s, path, boxes = rendered
    it = attach_boxes(conn_item(), boxes)
    paths = evidence_ablation.write_masked_images([it, conn_item(item_id="nobox")], path.parent, tmp_path / "m")
    assert set(paths) == {"c0"} and paths["c0"].exists()


# ---- blind baseline ---------------------------------------------------------------------------
def mr(item_id, correct):
    return ModelResult(item_id=item_id, model="blind", prompt_variant="blind", correct=correct)


def test_blind_analysis_task_level_and_item_level():
    cfg = BlindBaselineConfig(model="m")
    bools = [qa(i, answer="yes" if i % 2 else "no") for i in range(40)]
    ints = [qa(100 + i, task="count_nodes", t="int", answer=str(5 + i % 3), params={}) for i in range(40)]
    items = bools + ints
    # blind model is at chance on yes/no (alternating), perfect on count_nodes (leaky wording)
    res = [mr(it.item_id, n % 2 == 0) for n, it in enumerate(bools)] + [mr(it.item_id, True) for it in ints]
    rep = blind_baseline.analyze_blind(items, res, cfg)
    assert rep.flagged_tasks == ["count_nodes"] and rep.per_task["is_adjacent"]["flagged"] is False
    assert {i.item_id for i in ints} <= rep.leaky_item_ids           # non-bool correct -> dropped
    assert not (rep.leaky_item_ids & {i.item_id for i in bools})     # bool never dropped one by one
    none = blind_baseline.analyze_blind(items, res, cfg.model_copy(update={"policy": "none"}))
    assert not none.leaky_item_ids and none.flagged_tasks == ["count_nodes"]
    # yes/no is flagged when the blind model beats its baseline by a clear margin
    res2 = [mr(it.item_id, True) for it in bools]
    assert "is_adjacent" in blind_baseline.analyze_blind(bools, res2, cfg).flagged_tasks
    # failed calls are not judged
    bad = [ModelResult(item_id=bools[0].item_id, model="b", error="boom")]
    assert blind_baseline.analyze_blind(bools, bad, cfg).n_errors == 1


def test_blind_twins_follow_their_partner():
    cfg = BlindBaselineConfig(model="m")
    base = qa(0, task="count_nodes", t="int", answer="6", params={})
    twin = qa(1, task="count_nodes", t="int", answer="7", params={}, twin_of="i0")
    rep = blind_baseline.analyze_blind([base, twin], [mr("i0", True)], cfg)
    assert rep.leaky_item_ids == {"i0", "i1"}


class BlindFake(Adapter):
    """A blind model that 'knows' answers it should not (leaky wording) for the given questions."""
    def __init__(self, knows: dict[str, str]):
        super().__init__(ModelConfig(name="blind", provider="openai_compat", model_id="b", base_url="http://x"))
        self.knows = knows

    async def complete(self, prompt, image, *, max_tokens, temperature):
        assert image is None                                   # the blind gate must never send a picture
        q = prompt.user.split("Question: ")[1].split("\n")[0]
        return AdapterResponse(json.dumps({"answer": self.knows.get(q, "0")}), 10, 2, "stop")


def test_run_blind_baseline_end_to_end():
    items = [qa(i, task="count_nodes", t="int", answer=str(5 + i % 4), params={},
                question=f"How many nodes are there in diagram {i}?") for i in range(40)]
    knows = {it.question: it.answer for it in items}
    rep = asyncio.run(blind_baseline.run_blind_baseline(items, BlindFake(knows), BlindBaselineConfig(model="b")))
    assert rep.flagged_tasks == ["count_nodes"] and len(rep.leaky_item_ids) == 40
    assert rep.summary.n_called == 40
    clueless = asyncio.run(blind_baseline.run_blind_baseline(items, BlindFake({}), BlindBaselineConfig(model="b")))
    assert clueless.flagged_tasks == [] and clueless.leaky_item_ids == set()


def test_degenerate_answer_distribution_is_not_a_blind_leak():
    items = [qa(i, task="count_nodes", t="int", answer="6", params={}, question=f"q{i}") for i in range(30)]
    rep = blind_baseline.analyze_blind(items, [mr(it.item_id, True) for it in items], BlindBaselineConfig(model="b"))
    assert rep.flagged_tasks == []            # majority baseline is already 100%: nothing beyond a prior
