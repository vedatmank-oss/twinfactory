import math
import sys

import pandas as pd
import pytest

from twinfactory.analysis import metrics as M  # noqa: E402
from twinfactory.analysis.frame import build_frame  # noqa: E402
from twinfactory.analysis.report import build_report  # noqa: E402
from twinfactory.analysis.stats import cluster_bootstrap_ci, ece, mcnemar_exact, wilson  # noqa: E402
from twinfactory.schemas import ModelResult  # noqa: E402


def test_wilson_basics():
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and 0.40 < lo and hi < 0.60
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0
    assert math.isnan(wilson(0, 0)[0])


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 * 0.5 ** 10)
    assert mcnemar_exact(8, 2) == pytest.approx(0.109375)


def test_ece_perfect_and_overconfident():
    e, _ = ece([0.9] * 10, [True] * 9 + [False])
    assert e == pytest.approx(0.0, abs=1e-9)
    e2, _ = ece([0.95] * 10, [True] * 5 + [False] * 5)
    assert e2 == pytest.approx(0.45)


def test_bootstrap_ci_brackets_mean_and_needs_two_clusters():
    vals = [1, 1, 0, 1, 0, 1, 1, 0] * 5
    cl = [f"s{i // 2}" for i in range(len(vals))]
    lo, hi = cluster_bootstrap_ci(vals, cl, n_boot=300)
    assert lo <= sum(vals) / len(vals) <= hi
    assert math.isnan(cluster_bootstrap_ci([1, 0], ["a", "a"])[0])


def _frame(rows):
    base = dict(answered=True, parse_ok=True, format_ok=True, truncated=False, confidence=None, is_twin=False,
                pair_id=None, variant="direct", task_type="t", capability="c", answer_type="bool", gold="yes",
                pred="yes", scene_id="s", n_nodes=8, size="small (<=8)", links_f1=None, links_precision=None,
                links_recall=None, f1=None, cost_usd=0.0, latency_s=0.1, in_tok=1, out_tok=1, cached=False, error=None)
    return pd.DataFrame([base | r for r in rows])


def test_twin_consistency_separates_image_users_from_guessers():
    rows = []
    for i in range(10):
        # 'seer' answers both halves right; 'guesser' says "yes" to both
        for m, bp, tp in (("seer", "yes", "no"), ("guesser", "yes", "yes")):
            rows.append(dict(model=m, item_id=f"i{i}", pair_id=f"p{i}", gold="yes", pred=bp, correct=float(bp == "yes")))
            rows.append(dict(model=m, item_id=f"i{i}-tw", pair_id=f"p{i}", is_twin=True, gold="no", pred=tp, correct=float(tp == "no")))
    t = M.twin_consistency(_frame(rows)).set_index("model")
    assert t.loc["seer", "pair_acc"] == 1.0 and t.loc["seer", "flip_fail"] == 0.0
    assert t.loc["guesser", "pair_acc"] == 0.0 and t.loc["guesser", "flip_fail"] == 1.0


def test_perception_vs_reasoning_split():
    rows = [dict(model="m", item_id=f"i{i}", variant="enumerate", links_f1=f1, links_precision=f1, links_recall=f1, correct=c)
            for i, (f1, c) in enumerate([(1.0, 1.0), (1.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.4, 0.0)])]
    r = M.perception_vs_reasoning(_frame(rows)).iloc[0]
    assert r["errors_reasoning"] == 1 and r["errors_perception"] == 2
    assert r["acc_when_read_perfectly"] == 0.5 and r["graph_read_perfectly"] == 0.4


def test_failure_taxonomy_categories_are_exclusive():
    rows = [dict(model="m", item_id="a", correct=1.0),
            dict(model="m", item_id="b", correct=0.0, answer_type="int", gold="5", pred="6"),
            dict(model="m", item_id="c", correct=0.0, answer_type="int", gold="5", pred="9"),
            dict(model="m", item_id="d", correct=0.0, parse_ok=False, pred=None),
            dict(model="m", item_id="e", correct=0.0, parse_ok=False, truncated=True, pred=None),
            dict(model="m", item_id="f", correct=0.0, format_ok=False, pred=None),
            dict(model="m", item_id="g", correct=float("nan"), answered=False)]
    t = M.failure_taxonomy(_frame(rows)).iloc[0]
    assert (t["ok"], t["off_by_one"], t["wrong"], t["no_json"], t["truncated"], t["bad_format"], t["api_error"]) == (1, 1, 1, 1, 1, 1, 1)


def test_api_errors_excluded_from_accuracy_but_counted():
    rows = [dict(model="m", item_id="a", correct=1.0), dict(model="m", item_id="b", correct=float("nan"), answered=False)]
    t = M.accuracy_table(_frame(rows), ["model"]).iloc[0]
    assert t["n"] == 1 and t["accuracy"] == 1.0 and t["errors"] == 1


def test_full_report_on_generated_dataset(tmp_path):
    """Three fake models over a real generated dataset: a perfect one, an image-ignorer, a noisy one.
    The report must build and the twin test must rank them correctly."""
    import random

    from twinfactory.scene.generator import load_gen_config
    from twinfactory.tasks.question_gen import generate_dataset
    ds = generate_dataset(15, load_gen_config("easy"), base_seed=5)
    items = ds.items
    scenes = {sc.scene_id: sc for sc in ds.scenes}
    rng = random.Random(0)
    res = []
    base_answer = {i.question: i.answer for i in items if i.twin_of is None}
    for it in items:
        for model, pred in (("perfect", it.answer), ("ignorer", base_answer.get(it.question, it.answer)),
                            ("noisy", it.answer if rng.random() < 0.6 else "zzz")):
            ok = pred.casefold() == it.answer.casefold()
            res.append(ModelResult(item_id=it.item_id, model=model, parsed=pred, correct=ok, parse_ok=True,
                                   format_ok=True, confidence=0.9 if ok else 0.8, cost_usd=0.001))
    df = build_frame(items, scenes, res, ds.pairs)
    assert set(df["model"]) == {"perfect", "ignorer", "noisy"}
    tw = M.twin_consistency(df).set_index("model")
    assert tw.loc["perfect", "pair_acc"] == 1.0
    assert tw.loc["ignorer", "flip_fail"] == 1.0 and tw.loc["ignorer", "pair_acc"] == 0.0
    lb = M.leaderboard(df)
    assert lb.iloc[0]["model"] == "perfect"
    assert not M.pairwise_significance(df).empty
    text = build_report(df, tmp_path / "figures")
    for head in ("## 1. Leaderboard", "## 4. Twin test", "## 8. How models fail", "Limits of these results"):
        assert head in text
    assert (tmp_path / "figures" / "leaderboard.png").exists()
