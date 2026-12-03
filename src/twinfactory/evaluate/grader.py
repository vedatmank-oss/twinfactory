"""Deterministic exact-match and set-F1 grader for TwinFactory."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel

from twinfactory.evaluate.parser import ParsedResponse, normalize_answer, parse_response


class GradeResult(BaseModel):
    """Outcome of grading a parsed or raw model answer against ground truth."""

    correct: bool
    score: float
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    normalized_pred: Any = None
    normalized_gold: Any = None
    reason: str | None = None


def _canonical_edge(
    u: str,
    v: str,
    *,
    directed: bool,
    case_sensitive: bool,
) -> tuple[str, str]:
    """Canonicalize an edge pair for set comparison."""
    a = u if case_sensitive else u.lower()
    b = v if case_sensitive else v.lower()
    if directed:
        return (a, b)
    return (a, b) if a <= b else (b, a)


def _grade_edge_list(
    pred_edges: list[tuple[str, str]],
    gold_edges: list[tuple[str, str]],
    *,
    directed: bool,
    case_sensitive: bool,
) -> GradeResult:
    """Compute set precision, recall, and F1 over edge lists."""
    pred_set = {
        _canonical_edge(u, v, directed=directed, case_sensitive=case_sensitive)
        for u, v in pred_edges
    }
    gold_set = {
        _canonical_edge(u, v, directed=directed, case_sensitive=case_sensitive)
        for u, v in gold_edges
    }

    if not pred_set and not gold_set:
        return GradeResult(
            correct=True,
            score=1.0,
            precision=1.0,
            recall=1.0,
            f1=1.0,
            normalized_pred=sorted(pred_set),
            normalized_gold=sorted(gold_set),
        )

    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gold_set) if gold_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return GradeResult(
        correct=(pred_set == gold_set),
        score=f1,
        precision=precision,
        recall=recall,
        f1=f1,
        normalized_pred=sorted(pred_set),
        normalized_gold=sorted(gold_set),
        reason=None if pred_set == gold_set else "edge_set_mismatch",
    )


def grade_answer(
    pred_answer: Any,
    gold_answer: Any,
    *,
    answer_type: str = "str",
    directed: bool = False,
    case_sensitive: bool = False,
    float_tol: float = 1e-4,
) -> GradeResult:
    """Deterministically grade a prediction against a ground-truth answer."""
    norm_gold = normalize_answer(gold_answer, answer_type=answer_type)

    if pred_answer is None:
        return GradeResult(
            correct=False,
            score=0.0,
            normalized_pred=None,
            normalized_gold=norm_gold,
            reason="missing_prediction",
        )

    try:
        norm_pred = normalize_answer(pred_answer, answer_type=answer_type)
    except (TypeError, ValueError) as exc:
        return GradeResult(
            correct=False,
            score=0.0,
            normalized_pred=pred_answer,
            normalized_gold=norm_gold,
            reason=f"invalid_prediction:{exc}",
        )

    if answer_type == "edge_list":
        return _grade_edge_list(
            norm_pred,
            norm_gold,
            directed=directed,
            case_sensitive=case_sensitive,
        )

    if answer_type == "float":
        matched = math.isclose(norm_pred, norm_gold, rel_tol=0.0, abs_tol=float_tol)
    elif answer_type == "str" and not case_sensitive:
        matched = norm_pred.lower() == norm_gold.lower()
    else:
        matched = norm_pred == norm_gold

    return GradeResult(
        correct=matched,
        score=1.0 if matched else 0.0,
        normalized_pred=norm_pred,
        normalized_gold=norm_gold,
        reason=None if matched else "value_mismatch",
    )


def grade_raw_response(
    raw_text: str,
    gold_answer: Any,
    *,
    answer_type: str = "str",
    directed: bool = False,
    case_sensitive: bool = False,
    float_tol: float = 1e-4,
) -> tuple[ParsedResponse, GradeResult]:
    """Parse raw model text and grade the extracted answer in one step."""
    parsed = parse_response(raw_text, answer_type=answer_type)
    if not parsed.parsed_ok:
        norm_gold = normalize_answer(gold_answer, answer_type=answer_type)
        return parsed, GradeResult(
            correct=False,
            score=0.0,
            normalized_pred=None,
            normalized_gold=norm_gold,
            reason=f"parse_error:{parsed.error}",
        )

    grade = grade_answer(
        parsed.answer,
        gold_answer,
        answer_type=answer_type,
        directed=directed,
        case_sensitive=case_sensitive,
        float_tol=float_tol,
    )
    return parsed, grade
