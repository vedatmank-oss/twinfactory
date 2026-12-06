import asyncio
import json

import pytest
from PIL import Image

from fixtures.tiny import make_tiny
from twinfactory.evaluate.adapters.base import Adapter, AdapterResponse, ModelError, RetryableError
from twinfactory.evaluate.cache import ResponseCache, make_key
from twinfactory.evaluate.config import ModelConfig
from twinfactory.evaluate.cost import call_cost, estimate_run
from twinfactory.evaluate.adapters.base import Prompt, load_image
from twinfactory.evaluate.runner import RunConfig, load_results, run_evaluation
from twinfactory.schemas import QAItem


def mk_item(i, answer="yes", t="bool", scene="tiny"):
    return QAItem(item_id=f"i{i}", scene_id=scene, level=2, task_type="is_adjacent", capability="c",
                  question=f"Question {i}?", answer=answer, answer_type=t,
                  meta={"answer_hint": "Answer with exactly 'yes' or 'no'."})


class Fake(Adapter):
    def __init__(self, name="fake", answer="yes", fail_ids=(), retry_ids=(), max_conc=2, **kw):
        super().__init__(ModelConfig(name=name, provider="openai_compat", model_id=f"{name}-id",
                                     base_url="http://x", max_concurrency=max_conc, **kw))
        self.answer, self.fail_ids, self.retry_ids = answer, set(fail_ids), set(retry_ids)
        self.calls, self.live, self.peak, self.retried = 0, 0, 0, set()

    async def complete(self, prompt, image, *, max_tokens, temperature):
        qid = prompt.user.split("Question: ")[1].split("?")[0].replace("Question ", "")
        self.calls += 1
        self.live += 1
        self.peak = max(self.peak, self.live)
        await asyncio.sleep(0.005)
        self.live -= 1
        if qid in self.fail_ids:
            raise ModelError("HTTP 400: bad request")
        if qid in self.retry_ids and qid not in self.retried:
            self.retried.add(qid)
            raise RetryableError("HTTP 429", retry_after=0)
        return AdapterResponse(json.dumps({"answer": self.answer, "confidence": 0.8}), 100, 10, "stop")


@pytest.fixture()
def img(tmp_path):
    p = tmp_path / "tiny.png"
    Image.new("RGB", (60, 40), "white").save(p)
    return p


async def nosleep(_):
    return None


def go(items, adapters, img, **kw):
    kw.setdefault("sleep", nosleep)
    return asyncio.run(run_evaluation(items, adapters, lambda it: img, **kw))


def test_grades_and_records_everything(img):
    items = [mk_item(0, "yes"), mk_item(1, "no")]
    res, summ = go(items, [Fake(answer="yes")], img)
    assert [r.correct for r in res] == [True, False]
    r = res[0]
    assert (r.parse_ok, r.format_ok, r.confidence, r.input_tokens, r.output_tokens) == (True, True, 0.8, 100, 10)
    assert r.finish_reason == "stop" and r.latency_s is not None and r.metrics["model_id"] == "fake-id"
    assert (summ.n_jobs, summ.n_called, summ.n_cached, summ.n_errors) == (2, 2, 0, 0)
    assert summ.input_tokens == 200 and summ.spend_complete is False   # unpriced model -> cost unknown


def test_cache_means_second_run_makes_zero_calls(img):
    items = [mk_item(i) for i in range(5)]
    cache = ResponseCache(":memory:")
    a = Fake()
    r1, s1 = go(items, [a], img, cache=cache)
    assert a.calls == 5 and s1.n_called == 5 and len(cache) == 5
    b = Fake()
    r2, s2 = go(items, [b], img, cache=cache)
    assert b.calls == 0 and s2.n_cached == 5 and s2.n_called == 0 and s2.spend_usd == 0
    assert all(r.cached for r in r2) and [r.correct for r in r1] == [r.correct for r in r2]


def test_cache_key_sensitivity():
    p = Prompt("s", "u")
    base = dict(provider="a", model_id="m", base_url=None, variant="direct", prompt=p, image_sha="x",
                temperature=0.0, max_tokens=10)
    k = make_key(**base)
    assert k == make_key(**base)
    for change in [dict(model_id="m2"), dict(variant="cot"), dict(prompt=Prompt("s", "u2")), dict(image_sha="y"),
                   dict(temperature=0.5), dict(max_tokens=11), dict(provider="b"), dict(base_url="http://z")]:
        assert make_key(**{**base, **change}) != k, change


def test_errors_are_recorded_not_cached_and_retried_next_run(img, tmp_path):
    items = [mk_item(i) for i in range(3)]
    out, cache = tmp_path / "r.jsonl", ResponseCache(":memory:")
    a = Fake(fail_ids={"1"})
    res, summ = go(items, [a], img, cache=cache, out_path=out)
    bad = [r for r in res if r.error]
    assert len(bad) == 1 and bad[0].item_id == "i1" and bad[0].correct is None and "400" in bad[0].error
    assert summ.n_errors == 1 and len(cache) == 2                  # the failure was not cached
    b = Fake()                                                      # now healthy: only i1 is retried
    res2, s2 = go(items, [b], img, cache=cache, out_path=out)
    assert b.calls == 1 and s2.n_resumed == 2 and s2.n_errors == 0
    assert all(r.error is None and r.correct for r in res2)
    assert len(load_results(out)) == 3                              # duplicates collapse, last wins


def test_resume_skips_finished_jobs(img, tmp_path):
    items = [mk_item(i) for i in range(4)]
    out = tmp_path / "r.jsonl"
    go(items[:2], [Fake()], img, out_path=out)
    b = Fake()
    res, s = go(items, [b], img, out_path=out)
    assert b.calls == 2 and s.n_resumed == 2 and len(res) == 4


def test_transient_errors_retry_inside_the_run(img):
    a = Fake(retry_ids={"0", "1"})
    res, summ = go([mk_item(0), mk_item(1)], [a], img)
    assert all(r.error is None for r in res) and all(r.metrics["attempts"] == 2 for r in res)


def test_per_model_concurrency_limit_is_respected(img):
    a = Fake(max_conc=2)
    go([mk_item(i) for i in range(12)], [a], img, config=RunConfig(global_concurrency=50))
    assert a.peak <= 2


def test_blind_variant_sends_no_image_and_missing_images_are_errors(img, tmp_path):
    a = Fake()
    res, _ = asyncio.run(run_evaluation([mk_item(0)], [a], lambda it: None,
                                        config=RunConfig(variants=("blind",)), sleep=nosleep))
    assert res[0].error is None and a.calls == 1
    res, _ = asyncio.run(run_evaluation([mk_item(0)], [Fake()], lambda it: tmp_path / "nope.png", sleep=nosleep))
    assert "image missing" in res[0].error


def test_multiple_models_and_variants(img):
    items = [mk_item(0), mk_item(1)]
    res, s = go(items, [Fake("a"), Fake("b", answer="no")], img, config=RunConfig(variants=("direct", "cot")))
    assert len(res) == 8 and s.n_jobs == 8
    assert {(r.model, r.prompt_variant) for r in res} == {("a", "direct"), ("a", "cot"), ("b", "direct"), ("b", "cot")}


def test_enumerate_variant_adds_perception_metrics(img):
    class Enum(Fake):
        async def complete(self, prompt, image, *, max_tokens, temperature):
            return AdapterResponse('{"links": [["A","B"],["B","C"]], "answer": "yes", "confidence": 0.5}', 5, 5, "stop")
    scene = make_tiny()
    res, _ = go([mk_item(0)], [Enum()], img, scenes={"tiny": scene}, config=RunConfig(variants=("enumerate",)))
    assert res[0].correct and res[0].metrics["links_missed"] == 3 and res[0].metrics["links_hallucinated"] == 0


def test_garbage_reply_is_wrong_not_an_error(img):
    class Junk(Fake):
        async def complete(self, prompt, image, *, max_tokens, temperature):
            return AdapterResponse("I cannot tell.", 5, 5, "length")
    res, s = go([mk_item(0)], [Junk()], img)
    r = res[0]
    assert (r.error, r.correct, r.parse_ok, r.format_ok, r.finish_reason) == (None, False, False, False, "length")


def test_cost_and_estimate(img):
    priced = ModelConfig(name="p", provider="openai_compat", model_id="x", base_url="http://x",
                         price_in_per_mtok=3.0, price_out_per_mtok=15.0)
    assert call_cost(priced, 1_000_000, 100_000) == pytest.approx(4.5)
    assert call_cost(priced, None, 10) is None
    assert call_cost(ModelConfig(name="u", provider="openai", model_id="x"), 10, 10) is None
    a = Fake("p", price_in_per_mtok=3.0, price_out_per_mtok=15.0)
    cache = ResponseCache(":memory:")
    items = [mk_item(i) for i in range(4)]
    est = estimate_run(items, [a], ["direct"], lambda it: load_image(img), cache)
    assert est["per_model"]["p"]["calls"] == 4 and est["total_est_cost_usd"] > 0 and est["all_models_priced"]
    res, s = go(items[:2], [a], img, cache=cache)
    assert s.spend_usd > 0 and s.spend_complete
    est2 = estimate_run(items, [a], ["direct"], lambda it: load_image(img), cache)
    assert est2["per_model"]["p"]["calls"] == 2 and est2["per_model"]["p"]["cached"] == 2
