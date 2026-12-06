import json

from fixtures.tiny import make_tiny
from twinfactory.evaluate.grader import grade
from twinfactory.evaluate.parser import ParsedReply, parse_reply
from twinfactory.schemas import QAItem
from twinfactory.tasks.probe import make_probe_item


def item(answer, t, **kw):
    return QAItem(item_id="i", scene_id="tiny", level=1, task_type="x", capability="c",
                  question="q", answer=answer, answer_type=t, **kw)


def g(it, text, scene=None):
    return grade(it, parse_reply(text), scene)


def test_exact_types():
    assert g(item("yes", "bool"), '{"answer": "Yes"}').correct
    assert not g(item("yes", "bool"), '{"answer": "no"}').correct
    assert g(item("5", "int"), '{"answer": 5.0}').correct
    assert not g(item("5", "int"), '{"answer": 6}').correct
    assert g(item("SUB-3", "node"), '{"answer": "sub-3"}').correct          # case-insensitive
    assert g(item("A, B, C", "node_list"), '{"answer": ["C", "A", "B"]}').correct   # order-free
    assert not g(item("A, B, C", "node_list"), '{"answer": ["A", "B"]}').correct


def test_format_failures_are_distinct_from_wrong_answers():
    r = g(item("5", "int"), "I think it is five")
    assert (r.correct, r.format_ok, r.parsed) == (False, False, None)
    r = g(item("5", "int"), '{"answer": "five"}')
    assert (r.correct, r.format_ok) == (False, False)
    r = g(item("5", "int"), '{"answer": 4}')
    assert (r.correct, r.format_ok, r.parsed) == (False, True, "4")
    assert not grade(item("5", "int"), None).correct


def test_probe_item_grading_and_metrics():
    scene = make_tiny()
    probe = make_probe_item(scene)
    perfect = g(probe, json.dumps({"answer": json.loads(probe.answer)}), scene)
    assert perfect.correct and perfect.metrics["f1"] == 1.0
    partial = g(probe, '{"answer": [["A","B"],["A","F"]]}', scene)
    assert not partial.correct and partial.metrics["hallucinated"] == 1 and partial.metrics["missed"] == 4


def test_links_metrics_on_any_item_type():
    scene = make_tiny()
    reply = '{"links": [["A","B"],["B","C"],["B","D"],["C","D"],["E","F"]], "answer": "yes"}'
    r = g(item("yes", "bool"), reply, scene)
    assert r.correct and r.metrics["links_f1"] == 1.0
    wrong = '{"links": [["A","B"]], "answer": "yes"}'
    assert g(item("yes", "bool"), wrong, scene).metrics["links_missed"] == 4
    assert "links_f1" not in g(item("yes", "bool"), '{"answer": "yes"}', scene).metrics
