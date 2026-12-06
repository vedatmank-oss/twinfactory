import json

from fixtures.tiny import make_tiny
from twinfactory.tasks.probe import edge_list_gold, make_probe_item, parse_edge_list, score_edge_list


def test_gold_is_sorted_label_pairs():
    s = make_tiny()
    assert edge_list_gold(s) == [("A", "B"), ("B", "C"), ("B", "D"), ("C", "D"), ("E", "F")]
    item = make_probe_item(s)
    assert item.answer_type == "edge_list" and json.loads(item.answer)[0] == ["A", "B"]


def test_parse_handles_json_and_noise_and_hyphenated_labels():
    assert parse_edge_list('[["A","B"],["B","C"]]') == [("A", "B"), ("B", "C")]
    assert parse_edge_list('Sure! Here: [["SUB-3", "GEN-1"]] done') == [("SUB-3", "GEN-1")]
    assert parse_edge_list("[]") == []
    assert parse_edge_list("no idea") == []
    assert parse_edge_list("[A, B] and [C, D]") == [("A", "B"), ("C", "D")]


def test_scoring_perfect_partial_and_empty():
    gold = make_probe_item(make_tiny()).answer
    perfect = score_edge_list(gold, gold, directed=False)
    assert perfect["f1"] == 1.0 and perfect["missed"] == 0
    swapped = '[["B","A"],["C","B"],["D","B"],["D","C"],["F","E"]]'
    assert score_edge_list(swapped, gold, directed=False)["f1"] == 1.0   # undirected: order free
    assert score_edge_list(swapped, gold, directed=True)["f1"] < 1.0     # directed: order matters
    part = score_edge_list('[["A","B"],["A","F"]]', gold, directed=False)
    assert part["hallucinated"] == 1 and part["missed"] == 4 and 0 < part["f1"] < 0.5
    assert score_edge_list("garbage", gold, directed=False)["f1"] == 0.0
