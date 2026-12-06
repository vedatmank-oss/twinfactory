import json

import pytest

from twinfactory.evaluate.parser import extract_json_objects, normalize_answer, parse_reply
from twinfactory.evaluate.prompts import VARIANTS, build_prompt, max_tokens_for
from twinfactory.schemas import QAItem


def test_parse_reply_variants():
    assert parse_reply('{"answer": "yes", "confidence": 0.9}').answer == "yes"
    r = parse_reply('Let me think {a}. The route exists.\n```json\n{"answer": 3, "confidence": 85}\n```')
    assert r.parse_ok and r.answer == 3 and r.confidence == 0.85          # percent tolerated
    assert parse_reply('{"answer": "x"} then later {"answer": "y"}').answer == "y"   # last wins
    assert parse_reply('{"links": [["A","B"]], "answer": 1}').links == [["A", "B"]]
    for bad in ["", "no json here", '{"answer": "yes"', '{"confidence": 0.5}', "[1,2]"]:
        assert not parse_reply(bad).parse_ok, bad
    assert parse_reply('{"answer": "a {brace} in string"}').answer == "a {brace} in string"
    assert parse_reply('{"answer": 1, "confidence": 7}').confidence == 0.07   # 1..100 read as percent
    assert parse_reply('{"answer": 1, "confidence": 150}').confidence is None  # out of range ignored
    assert parse_reply('{"answer": 1, "confidence": -0.2}').confidence is None


def test_extract_skips_broken_outer_object():
    assert extract_json_objects('{ broken {"answer": 2} }') == [{"answer": 2}]


@pytest.mark.parametrize("raw,t,want", [
    (True, "bool", "yes"), ("No.", "bool", "no"), (" TRUE ", "bool", "yes"), ("maybe", "bool", None),
    (1, "bool", None),
    (7, "int", "7"), (7.0, "int", "7"), (7.5, "int", None), ("7", "int", "7"), ("7.", "int", "7"),
    ("7.0", "int", "7"), ("seven", "int", None), (True, "int", None), ("-2", "int", "-2"),
    (" SUB-3. ", "node", "SUB-3"), (["A"], "node", "A"), ("", "node", None), (5, "node", None),
    ("B, A", "node_list", "A, B"), (["B", "A", "A"], "node_list", "A, B"), ("[B; A]", "node_list", "A, B"),
    ([], "node_list", ""), (3, "node_list", None),
])
def test_normalize(raw, t, want):
    assert normalize_answer(raw, t) == want


def test_normalize_edge_list():
    out = normalize_answer([["B", "A"], ["A", "C"], ["B", "A"]], "edge_list")
    assert json.loads(out) == [["A", "C"], ["B", "A"]]
    assert json.loads(normalize_answer('[["SUB-1","GEN-2"]]', "edge_list")) == [["SUB-1", "GEN-2"]]
    assert normalize_answer(5, "edge_list") is None


def _item(**kw):
    base = dict(item_id="i", scene_id="s", level=2, task_type="is_adjacent", capability="c",
                question="Is there a direct link between A and B?", answer="yes", answer_type="bool",
                meta={"answer_hint": "Answer with exactly 'yes' or 'no'."})
    base.update(kw)
    return QAItem(**base)


def test_prompts():
    it = _item()
    for v in VARIANTS:
        p = build_prompt(it, v)
        assert it.question in p.user and "JSON" in p.user
    assert "cannot see" in build_prompt(it, "blind").system
    assert "links" in build_prompt(it, "enumerate").user
    with pytest.raises(ValueError):
        build_prompt(it, "nope")


def test_max_tokens_budget():
    assert max_tokens_for(_item(), "direct", None) == 256
    assert max_tokens_for(_item(), "cot", None) == 2048
    assert max_tokens_for(_item(), "direct", 4096) == 4096      # model override wins when larger
    assert max_tokens_for(_item(), "cot", 100) == 2048          # never below the variant's need
    assert max_tokens_for(_item(answer_type="edge_list", answer="[]"), "direct", None) >= 1500
