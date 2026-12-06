"""Dataset-level balance check: no answer prior should let a guesser score well.

Looks at original (non-twin) items only, because a twin deliberately flips its partner's answer.
  * yes/no: overall share of 'yes', and per task type once there are enough items
  * everything else: the most common answer's share per task type (the majority-class baseline)
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field

from twinfactory.schemas import QAItem


@dataclass
class BalanceReport:
    passed: bool
    yes_share: float | None
    n_bool: int
    per_task: dict[str, dict] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


def majority_baselines(items: list[QAItem]) -> dict[str, float]:
    """Per task type: share of the most common gold answer (what a prior-only guesser gets)."""
    by: dict[str, list[str]] = collections.defaultdict(list)
    for it in items:
        by[it.task_type].append(it.answer)
    return {t: collections.Counter(a).most_common(1)[0][1] / len(a) for t, a in by.items()}


def check_balance(items: list[QAItem], *, yes_range: tuple[float, float] = (0.40, 0.60),
                  max_majority: float = 0.45, min_n: int = 20) -> BalanceReport:
    base = [i for i in items if i.twin_of is None]
    per_task: dict[str, dict] = {}
    problems: list[str] = []
    by: dict[str, list[QAItem]] = collections.defaultdict(list)
    for it in base:
        by[it.task_type].append(it)
    for task, group in sorted(by.items()):
        counts = collections.Counter(i.answer for i in group)
        top_ans, top_n = counts.most_common(1)[0]
        row = {"n": len(group), "majority_answer": top_ans, "majority_share": round(top_n / len(group), 3),
               "n_distinct": len(counts)}
        per_task[task] = row
        if len(group) < min_n:
            continue
        if group[0].answer_type == "bool":
            lo, hi = yes_range
            share = counts.get("yes", 0) / len(group)
            if not lo <= share <= hi:
                problems.append(f"{task}: yes-share {share:.2f} outside [{lo}, {hi}] (n={len(group)})")
        elif task != "edge_list" and top_n / len(group) > max_majority:
            problems.append(f"{task}: answer {top_ans!r} is {top_n / len(group):.0%} of items (limit {max_majority:.0%})")
    bools = [i for i in base if i.answer_type == "bool"]
    yes_share = (sum(1 for i in bools if i.answer == "yes") / len(bools)) if bools else None
    if yes_share is not None and len(bools) >= min_n and not yes_range[0] <= yes_share <= yes_range[1]:
        problems.append(f"overall yes-share {yes_share:.2f} outside {yes_range}")
    return BalanceReport(not problems, yes_share, len(bools), per_task, problems)
