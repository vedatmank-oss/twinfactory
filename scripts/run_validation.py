"""Run the validation gates over a generated dataset and write the report.

Usage:
    python scripts/run_validation.py --data data/sample --images data/sample/images
    python scripts/run_validation.py --data data/sample --images data/sample/images --blind   # + blind-baseline gate (API calls)

Writes into --data:  accepted_items.jsonl, rejections.jsonl, validation_report.md
and copies the report to results/validation_report.md.
M2's gates plug in via validate_dataset(extra_gates=[("render_consistency", fn), ("legibility", fn)]).
"""
from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twinfactory.evaluate.adapters import build_adapter  # noqa: E402
from twinfactory.evaluate.cache import ResponseCache  # noqa: E402
from twinfactory.evaluate.config import load_models  # noqa: E402
from twinfactory.utils.dataset import load_dataset_dir  # noqa: E402
from twinfactory.validate.pipeline import BlindSetup, validate_dataset  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sample")
    ap.add_argument("--images", default=None, help="folder with <scene_id>.png (skips the ablation gate if absent)")
    ap.add_argument("--models", default="configs/models.yaml")
    ap.add_argument("--blind", action="store_true", help="also run the blind-baseline gate (costs API calls)")
    ap.add_argument("--cache", default="cache/responses.sqlite3")
    ap.add_argument("--report", default="results/validation_report.md")
    ap.add_argument("--no-render-gates", action="store_true",
                    help="skip the render-consistency and legibility gates")
    a = ap.parse_args()

    scenes, items, pairs = load_dataset_dir(a.data)
    print(f"loaded {len(items)} items, {len(scenes)} scenes, {len(pairs)} twin pairs")

    blind, adapter = None, None
    if a.blind:
        mf = load_models(a.models)
        if mf.blind_baseline is None:
            print("configs/models.yaml has no blind_baseline section", file=sys.stderr)
            return 2
        adapter = build_adapter(mf.get(mf.blind_baseline.model))
        blind = BlindSetup(adapter, mf.blind_baseline, ResponseCache(a.cache),
                           out_path=Path("results/raw/blind_baseline.jsonl"))

    extra = []
    if a.images and not a.no_render_gates:
        from twinfactory.render.gates import RENDER_GATES
        extra = [(fn.__name__.removeprefix("check_"), fn) for fn in RENDER_GATES]

    report = validate_dataset(items, scenes, images_dir=a.images, extra_gates=extra, blind=blind)
    if adapter is not None:
        asyncio.run(adapter.aclose())
    report.write(a.data)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(a.data) / "validation_report.md", a.report)

    print(f"accepted {report.n_accepted}/{report.total}  ({len(report.rejections)} rejection records)")
    for g, s in report.gate_stats.items():
        print(f"  {g:<18} evaluated {s['evaluated']:>5}  passed {s['passed']:>5}  skipped {s['skipped']:>5}")
    if report.balance and not report.balance.passed:
        print("BALANCE FLAGGED:", *report.balance.problems, sep="\n  ")
    print(f"report: {a.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
