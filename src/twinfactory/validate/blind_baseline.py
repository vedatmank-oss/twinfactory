"""Blind-baseline gate (Task 4): can a model with NO image answer the question?

The question text alone must not give the answer away. A single blind guess on a yes/no item is
right half the time by luck, so judging items one by one would be nonsense for those. So:
  * task level (all types): accuracy is compared with the majority-class baseline using an exact
    one-sided binomial test; a task type well above its baseline "leaks" through its wording.
  * item level (policy "non_bool", default): a non-yes/no item the blind model answers correctly is
    dropped, since luck on a many-valued answer is rare. Use policy "none" to only report.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field

from twinfactory.evaluate.adapters.base import Adapter
from twinfactory.evaluate.cache import ResponseCache
from twinfactory.evaluate.config import BlindBaselineConfig
from twinfactory.evaluate.runner import RunConfig, RunSummary, run_evaluation  # noqa: F401
from twinfactory.schemas import ModelResult, QAItem
from twinfactory.validate.balance import majority_baselines
from twinfactory.validate.common import binom_sf


@dataclass
class BlindReport:
    per_task: dict[str, dict] = field(default_factory=dict)
    flagged_tasks: list[str] = field(default_factory=list)
    leaky_item_ids: set[str] = field(default_factory=set)
    n_errors: int = 0
    summary: RunSummary | None = None


def analyze_blind(items: list[QAItem], results: list[ModelResult], cfg: BlindBaselineConfig) -> BlindReport:
    """Pure analysis step (testable without any model)."""
    base = majority_baselines([i for i in items if i.twin_of is None])
    by_id = {i.item_id: i for i in items}
    per_item: dict[str, list[bool]] = collections.defaultdict(list)
    n_err = 0
    for r in results:
        if r.error is not None or r.correct is None:
            n_err += 1
            continue
        per_item[r.item_id].append(bool(r.correct))
    rep = BlindReport(n_errors=n_err)

    by_task: dict[str, list[bool]] = collections.defaultdict(list)
    for iid, vals in per_item.items():
        it = by_id[iid]
        if it.twin_of is not None:
            continue                                   # score originals only; twins share the wording
        by_task[it.task_type].extend(vals)
        if cfg.policy == "all" or (cfg.policy == "non_bool" and it.answer_type != "bool"):
            if any(vals):
                rep.leaky_item_ids.add(iid)
    for task, vals in sorted(by_task.items()):
        n, k = len(vals), sum(vals)
        chance = base.get(task, 0.5)
        p = binom_sf(k, n, chance)
        row = {"n": n, "blind_accuracy": round(k / n, 3), "chance": round(chance, 3), "p_value": p,
               "flagged": n >= cfg.min_n and p < cfg.alpha and k / n - chance >= cfg.margin}
        rep.per_task[task] = row
        if row["flagged"]:
            rep.flagged_tasks.append(task)
    # twins inherit their partner's verdict so pairs stay intact
    for it in items:
        if it.twin_of in rep.leaky_item_ids:
            rep.leaky_item_ids.add(it.item_id)
    return rep


async def run_blind_baseline(items: list[QAItem], adapter: Adapter, cfg: BlindBaselineConfig, *,
                             cache: ResponseCache | None = None, out_path=None, sleep=None) -> BlindReport:
    """Ask the blind model every question once (no image, temperature from the model config), then analyse.

    One pass only: at temperature 0 repeated samples return the same reply, so extra samples would
    add cost without information.
    """
    kwargs = {} if sleep is None else {"sleep": sleep}
    results, summary = await run_evaluation(items, [adapter], lambda it: None, cache=cache,
                                            config=RunConfig(variants=("blind",)), out_path=out_path, **kwargs)
    rep = analyze_blind(items, results, cfg)
    rep.summary = summary
    return rep
