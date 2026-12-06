"""Run every validation gate, log rejections with reasons, keep twin pairs intact (Task 4).

Item gates (cheap, deterministic, each evaluated on every item so pass rates are comparable):
    construction, redundant_solver, evidence_ablation (needs images), + any extra gates (M2's
    render_consistency / legibility plug in here)
Model gate (optional, costs API calls, runs only on items that survived the cheap gates):
    blind_baseline
Dataset gate (report only): balance

An item rejected by any gate is rejected; its twin partner goes with it, because a twin pair is
only meaningful when both halves exist.
Extra gate signature: fn(item: QAItem, scene: SceneSpec, images_dir: Path | None) -> GateResult
"""
from __future__ import annotations

import asyncio
import collections
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from twinfactory.evaluate.adapters.base import Adapter
from twinfactory.evaluate.cache import ResponseCache
from twinfactory.evaluate.config import BlindBaselineConfig
from twinfactory.schemas import QAItem, SceneSpec
from twinfactory.utils.dataset import image_path_for
from twinfactory.utils.io import write_jsonl
from twinfactory.validate import blind_baseline, construction, evidence_ablation, redundant_solver
from twinfactory.validate.balance import BalanceReport, check_balance
from twinfactory.validate.common import GateResult

ItemGate = Callable[[QAItem, SceneSpec, "Path | None"], GateResult]


@dataclass
class BlindSetup:
    adapter: Adapter
    cfg: BlindBaselineConfig
    cache: ResponseCache | None = None
    out_path: str | Path | None = None


@dataclass
class ValidationReport:
    total: int
    accepted: list[QAItem]
    rejections: list[dict]                       # {item_id, gate, reason}
    gate_stats: dict[str, dict]                  # gate -> {evaluated, passed, skipped}
    balance: BalanceReport | None = None
    blind: blind_baseline.BlindReport | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def n_accepted(self) -> int:
        return len(self.accepted)

    def to_markdown(self) -> str:
        L = ["# Validation report", "",
             f"Items evaluated: **{self.total}** | accepted: **{self.n_accepted}** "
             f"({self.n_accepted / max(1, self.total):.1%}) | rejected: **{self.total - self.n_accepted}**", "",
             "## Gate pass rates", "",
             "| Gate | Evaluated | Passed | Pass rate | Skipped |", "|---|---:|---:|---:|---:|"]
        for g, s in self.gate_stats.items():
            rate = f"{s['passed'] / s['evaluated']:.1%}" if s["evaluated"] else "n/a"
            L.append(f"| {g} | {s['evaluated']} | {s['passed']} | {rate} | {s['skipped']} |")
        reasons = collections.Counter((r["gate"], r["reason"].split(":")[0][:70]) for r in self.rejections)
        if reasons:
            L += ["", "## Most common rejection reasons", "", "| Gate | Reason | Count |", "|---|---|---:|"]
            L += [f"| {g} | {why} | {n} |" for (g, why), n in reasons.most_common(12)]
        by_level = collections.Counter(i.level for i in self.accepted)
        L += ["", "## Accepted items per level", "", "| Level | Items |", "|---|---:|"]
        L += [f"| L{lv} | {n} |" for lv, n in sorted(by_level.items())]
        if self.balance is not None:
            b = self.balance
            ys = f"{b.yes_share:.2f}" if b.yes_share is not None else "n/a"
            L += ["", "## Answer balance (accepted, original items)", "",
                  f"Yes-share over {b.n_bool} yes/no items: **{ys}**. Status: **{'PASS' if b.passed else 'FLAGGED'}**."]
            L += [f"- {p}" for p in b.problems]
            L += ["", "| Task | n | Most common answer | Share |", "|---|---:|---|---:|"]
            L += [f"| {t} | {r['n']} | {r['majority_answer']} | {r['majority_share']:.0%} |"
                  for t, r in b.per_task.items()]
        if self.blind is not None:
            L += ["", "## Blind baseline (model sees the question only)", "",
                  f"Flagged task types: **{', '.join(self.blind.flagged_tasks) or 'none'}**. "
                  f"Items dropped as answerable without the image: **{len(self.blind.leaky_item_ids)}**.", "",
                  "| Task | n | Blind accuracy | Majority baseline | p-value | Flagged |", "|---|---:|---:|---:|---:|---|"]
            L += [f"| {t} | {r['n']} | {r['blind_accuracy']:.2f} | {r['chance']:.2f} | {r['p_value']:.3g} | "
                  f"{'yes' if r['flagged'] else 'no'} |" for t, r in self.blind.per_task.items()]
        if self.notes:
            L += ["", "## Notes", ""] + [f"- {n}" for n in self.notes]
        return "\n".join(L) + "\n"

    def write(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_jsonl(out / "accepted_items.jsonl", self.accepted)
        write_jsonl(out / "rejections.jsonl", self.rejections)
        (out / "validation_report.md").write_text(self.to_markdown(), encoding="utf-8")


def _partners(items: list[QAItem]) -> dict[str, str]:
    """item_id -> twin partner id (both directions)."""
    ids = {i.item_id for i in items}
    m: dict[str, str] = {}
    for it in items:
        if it.twin_of and it.twin_of in ids:
            m[it.item_id] = it.twin_of
            m[it.twin_of] = it.item_id
    return m


def validate_dataset(
    items: list[QAItem],
    scenes: dict[str, SceneSpec],
    *,
    images_dir: str | Path | None = None,
    extra_gates: Iterable[tuple[str, ItemGate]] = (),
    blind: BlindSetup | None = None,
    check_ablation: bool = True,
) -> ValidationReport:
    images = Path(images_dir) if images_dir else None
    gates: list[tuple[str, ItemGate]] = [
        ("construction", lambda it, sc, im: construction.check_item(it, sc)),
        ("redundant_solver", lambda it, sc, im: redundant_solver.check_item(it, sc) if sc else
         GateResult.fail("redundant_solver", "scene not found")),
    ]
    notes: list[str] = []
    skipped_ablation = 0
    if check_ablation:
        gates.append(("evidence_ablation", None))  # type: ignore[arg-type]  # handled inline (needs image path)
    gates.extend(extra_gates)

    stats = {name: {"evaluated": 0, "passed": 0, "skipped": 0} for name, _ in gates}
    failed: dict[str, list[GateResult]] = collections.defaultdict(list)

    for it in items:
        sc = scenes.get(it.scene_id)
        for name, fn in gates:
            if name == "evidence_ablation":
                if images is None or not it.evidence_boxes:
                    stats[name]["skipped"] += 1
                    skipped_ablation += 1
                    continue
                res = evidence_ablation.check_item(it, sc, image_path_for(images, it.scene_id)) if sc else \
                    GateResult.fail(name, "scene not found")
            else:
                try:
                    res = fn(it, sc, images)  # type: ignore[arg-type]
                except Exception as exc:  # a crashing gate must reject loudly, never pass silently
                    res = GateResult.fail(name, f"gate crashed: {type(exc).__name__}: {exc}")
            stats[name]["evaluated"] += 1
            if res.passed:
                stats[name]["passed"] += 1
            else:
                failed[it.item_id].append(res)
    if skipped_ablation:
        notes.append(f"evidence_ablation skipped for {skipped_ablation} items (no images dir or no evidence boxes yet)")

    rejected: dict[str, list[GateResult]] = dict(failed)
    partner = _partners(items)

    # optional model gate, only on survivors
    blind_report = None
    if blind is not None:
        survivors = [i for i in items if i.item_id not in rejected]
        blind_report = asyncio.run(blind_baseline.run_blind_baseline(
            survivors, blind.adapter, blind.cfg, cache=blind.cache, out_path=blind.out_path))
        stats["blind_baseline"] = {"evaluated": len(survivors),
                                   "passed": len(survivors) - len(blind_report.leaky_item_ids), "skipped": 0}
        for iid in blind_report.leaky_item_ids:
            rejected.setdefault(iid, []).append(GateResult.fail("blind_baseline", "answered correctly without the image"))
        if blind_report.n_errors:
            notes.append(f"blind baseline: {blind_report.n_errors} model calls failed (those items were not judged)")

    log: list[dict] = []
    for iid, results in rejected.items():
        for r in results:
            log.append({"item_id": iid, "gate": r.gate, "reason": r.reason})
    for iid in list(rejected):                      # twin integrity: partner goes with it
        p = partner.get(iid)
        if p and p not in rejected:
            rejected[p] = [GateResult.fail("twin_integrity", f"twin partner {iid} was rejected")]
            log.append({"item_id": p, "gate": "twin_integrity", "reason": f"twin partner {iid} was rejected"})

    accepted = [i for i in items if i.item_id not in rejected]
    balance = check_balance(accepted) if accepted else None
    return ValidationReport(len(items), accepted, log, stats, balance, blind_report, notes)
