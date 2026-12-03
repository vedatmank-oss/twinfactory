"""Unit tests for prompt building, strict-JSON parsing, and deterministic grading."""

from __future__ import annotations

import unittest

from twinfactory.evaluate.grader import grade_answer, grade_raw_response
from twinfactory.evaluate.parser import parse_response
from twinfactory.evaluate.prompts import PROMPT_VARIANTS, build_prompt


class TestPrompts(unittest.TestCase):
    def test_variants_require_json_and_confidence(self) -> None:
        self.assertGreaterEqual(len(PROMPT_VARIANTS), 2)
        for name in PROMPT_VARIANTS:
            sys_p, user_p = build_prompt("How many nodes?", variant=name, answer_type="int")
            self.assertIn('"answer"', sys_p)
            self.assertIn('"confidence"', sys_p)
            self.assertIn("How many nodes?", user_p)

    def test_unknown_variant_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_prompt("How many nodes?", variant="unknown_variant")


class TestParser(unittest.TestCase):
    def test_parses_strict_json_and_fenced_cot_json(self) -> None:
        direct = parse_response('{"answer": "5", "confidence": 0.9}', answer_type="int")
        self.assertTrue(direct.parsed_ok)
        self.assertEqual(direct.answer, 5)
        self.assertAlmostEqual(direct.confidence or 0.0, 0.9)

        cot = parse_response(
            "Step 1: I see nodes A, B, C.\n"
            "Step 2: There is an edge between A and B.\n"
            "```json\n"
            '{"answer": "yes", "confidence": 85}\n'
            "```",
            answer_type="bool",
        )
        self.assertTrue(cot.parsed_ok)
        self.assertIs(cot.answer, True)
        self.assertAlmostEqual(cot.confidence or 0.0, 0.85)

    def test_parses_trailing_json_without_fences(self) -> None:
        raw = 'Reasoning with {braces} in prose.\nFinal: {"answer": "Substation-7", "confidence": 0.72}'
        parsed = parse_response(raw, answer_type="str")
        self.assertTrue(parsed.parsed_ok)
        self.assertEqual(parsed.answer, "Substation-7")
        self.assertAlmostEqual(parsed.confidence or 0.0, 0.72)

    def test_parses_edge_list_with_hyphenated_labels(self) -> None:
        raw = '{"answer": [["Substation-7", "Substation-12"], ["Substation-12", "Hub-1"]], "confidence": 0.8}'
        parsed = parse_response(raw, answer_type="edge_list")
        self.assertTrue(parsed.parsed_ok)
        self.assertEqual(
            parsed.answer,
            [("Substation-7", "Substation-12"), ("Substation-12", "Hub-1")],
        )

        text_edges = parse_response(
            '{"answer": ["Substation-7 - Substation-12", "Hub-1 -> Hub-2"], "confidence": 0.6}',
            answer_type="edge_list",
        )
        self.assertTrue(text_edges.parsed_ok)
        self.assertEqual(
            text_edges.answer,
            [("Substation-7", "Substation-12"), ("Hub-1", "Hub-2")],
        )

    def test_rejects_malformed_or_non_int(self) -> None:
        self.assertFalse(parse_response("", answer_type="int").parsed_ok)
        self.assertFalse(parse_response('{"confidence": 0.5}', answer_type="int").parsed_ok)
        self.assertFalse(parse_response('{"answer": 3.5, "confidence": 0.5}', answer_type="int").parsed_ok)


class TestGrader(unittest.TestCase):
    def test_scalar_exact_matches(self) -> None:
        self.assertTrue(grade_answer(4, 4, answer_type="int").correct)
        self.assertTrue(grade_answer("yes", True, answer_type="bool").correct)
        self.assertTrue(grade_answer("substation-7", "Substation-7", answer_type="str").correct)
        self.assertTrue(grade_answer(2.50001, 2.5, answer_type="float").correct)
        self.assertFalse(grade_answer(3, 4, answer_type="int").correct)

    def test_undirected_vs_directed_edge_list_f1(self) -> None:
        gold = [("A", "B"), ("B", "C")]
        # Reversed undirected edge counts as exact match.
        res_undir = grade_answer([("B", "A"), ("C", "B")], gold, answer_type="edge_list", directed=False)
        self.assertTrue(res_undir.correct)
        self.assertAlmostEqual(res_undir.f1 or 0.0, 1.0)

        # Reversed directed edge does NOT match.
        res_dir = grade_answer([("B", "A"), ("B", "C")], gold, answer_type="edge_list", directed=True)
        self.assertFalse(res_dir.correct)
        self.assertAlmostEqual(res_dir.precision or 0.0, 0.5)
        self.assertAlmostEqual(res_dir.recall or 0.0, 0.5)
        self.assertAlmostEqual(res_dir.f1 or 0.0, 0.5)

    def test_grade_raw_response_handles_parse_failure(self) -> None:
        parsed, grade = grade_raw_response("not json at all", 5, answer_type="int")
        self.assertFalse(parsed.parsed_ok)
        self.assertFalse(grade.correct)
        self.assertEqual(grade.score, 0.0)
        self.assertIn("parse_error", grade.reason or "")


if __name__ == "__main__":
    unittest.main()
