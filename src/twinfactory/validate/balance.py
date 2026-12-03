"""Answer-distribution balance auditing across generated QA items."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Any, Iterable

from pydantic import BaseModel, Field


class TaskBalanceStats(BaseModel):
    """Balance summary for a single question template/task type."""

    task_type: str
    total_count: int
    unique_answers: int
    counts: dict[str, int]
    majority_answer: str
    majority_fraction: float
    min_class_fraction: float
    normalized_entropy: float
    is_balanced: bool
    warnings: list[str] = Field(default_factory=list)


class BalanceReport(BaseModel):
    """Aggregate answer-balance audit across all task types."""

    total_items: int
    all_balanced: bool
    per_task: dict[str, TaskBalanceStats]


def _extract_field(item: Any, key: str) -> Any:
    """Read a field from either a dict or an attribute-bearing object."""
    if isinstance(item, dict):
        return item[key]
    return getattr(item, key)


def _canonical_answer_key(answer: Any) -> str:
    """Normalize answers into stable bucket keys for frequency counting."""
    if isinstance(answer, bool):
        return "true" if answer else "false"
    if isinstance(answer, float) and answer.is_integer():
        return str(int(answer))
    if isinstance(answer, list):
        return repr(answer)
    return str(answer).strip()


def _normalized_entropy(counts: list[int]) -> float:
    """Compute Shannon entropy normalized to ``[0.0, 1.0]``."""
    total = sum(counts)
    k = len(counts)
    if total == 0 or k <= 1:
        return 0.0
    entropy = -sum((c / total) * math.log2(c / total) for c in counts if c > 0)
    return entropy / math.log2(k)


def check_balance(
    items: Iterable[Any],
    *,
    max_majority_fraction: float = 0.70,
    min_unique_answers: int = 2,
    min_group_size: int = 10,
) -> BalanceReport:
    """Audit answer distribution per ``task_type`` across a batch of QA items."""
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    total_items = 0

    for item in items:
        task_type = str(_extract_field(item, "task_type"))
        answer_key = _canonical_answer_key(_extract_field(item, "answer"))
        grouped[task_type][answer_key] += 1
        total_items += 1

    per_task: dict[str, TaskBalanceStats] = {}
    all_balanced = True

    for task_type in sorted(grouped):
        counter = grouped[task_type]
        count = sum(counter.values())
        maj_answer, maj_count = counter.most_common(1)[0]
        min_count = min(counter.values())
        maj_frac = maj_count / count
        min_frac = min_count / count
        entropy = _normalized_entropy(list(counter.values()))

        warnings: list[str] = []
        if count >= min_group_size:
            if len(counter) < min_unique_answers:
                warnings.append(
                    f"too_few_unique_answers:{len(counter)}<{min_unique_answers}"
                )
            if maj_frac > max_majority_fraction:
                warnings.append(
                    f"majority_skew:{maj_frac:.3f}>{max_majority_fraction:.3f}"
                )

        is_balanced = len(warnings) == 0
        if not is_balanced:
            all_balanced = False

        per_task[task_type] = TaskBalanceStats(
            task_type=task_type,
            total_count=count,
            unique_answers=len(counter),
            counts=dict(counter),
            majority_answer=maj_answer,
            majority_fraction=maj_frac,
            min_class_fraction=min_frac,
            normalized_entropy=entropy,
            is_balanced=is_balanced,
            warnings=warnings,
        )

    return BalanceReport(
        total_items=total_items,
        all_balanced=all_balanced,
        per_task=per_task,
    )


def select_balanced_indices(
    items: list[Any],
    *,
    max_per_class_ratio: float = 2.0,
    seed: int = 42,
) -> list[int]:
    """Return sorted indices after capping over-represented answer classes per task."""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_task: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))

    for idx, item in enumerate(items):
        task_type = str(_extract_field(item, "task_type"))
        ans_key = _canonical_answer_key(_extract_field(item, "answer"))
        buckets[(task_type, ans_key)].append(idx)
        by_task[task_type][ans_key].append(idx)

    keep: list[int] = []
    for task_type, ans_map in by_task.items():
        if len(ans_map) <= 1:
            for idxs in ans_map.values():
                keep.extend(idxs)
            continue
        min_size = min(len(idxs) for idxs in ans_map.values())
        cap = max(1, int(math.floor(min_size * max_per_class_ratio)))
        for ans_key in sorted(ans_map):
            idxs = list(ans_map[ans_key])
            if len(idxs) > cap:
                rng.shuffle(idxs)
                idxs = idxs[:cap]
            keep.extend(idxs)

    return sorted(keep)
