"""Build a finished dataset in one command: scenes -> layout -> images -> questions -> gates.

    python scripts/build_dataset.py --difficulty medium --scenes 60 --out data/final

Stages, in the order they have to happen:
  1. sample scenes and lay them out for legibility (the layout is the positions_fn, so M1's
     crossing questions are computed from the same coordinates the picture is drawn from)
  2. generate questions, reference answers and twins
  3. render every scene, including twin scenes, and attach evidence boxes
  4. run every validation gate and write accepted_items.jsonl + rejections.jsonl + the report
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twinfactory.render.gates import RENDER_GATES  # noqa: E402
from twinfactory.render.layout import make_positions_fn  # noqa: E402
from twinfactory.render.renderer import attach_boxes, render_scene  # noqa: E402
from twinfactory.scene.generator import load_gen_config  # noqa: E402
from twinfactory.tasks.question_gen import generate_dataset, write_dataset  # noqa: E402
from twinfactory.utils.dataset import image_path_for  # noqa: E402
from twinfactory.validate.pipeline import validate_dataset  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--difficulty", default="medium", help="easy | medium | hard, or a config path")
    ap.add_argument("--scenes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/final")
    ap.add_argument("--report", default="results/validation_report.md")
    ap.add_argument("--no-gates", action="store_true", help="write the raw dataset without validating")
    a = ap.parse_args()

    out = Path(a.out)
    images = out / "images"
    cfg = load_gen_config(a.difficulty)

    t0 = time.time()
    print(f"[1/4] sampling and laying out {a.scenes} {cfg.name} scenes ...")
    ds = generate_dataset(a.scenes, cfg, base_seed=a.seed, positions_fn=make_positions_fn())
    print(f"      {len(ds.scenes)} scenes (incl. twins), {len(ds.items)} items, "
          f"{len(ds.pairs)} twin pairs  [{time.time() - t0:.0f}s]")

    print(f"[2/4] rendering to {images} ...")
    boxes: dict[str, dict] = {}
    for sc in ds.scenes:
        boxes[sc.scene_id] = render_scene(sc, image_path_for(images, sc.scene_id)).boxes

    print("[3/4] attaching evidence boxes ...")
    items = [attach_boxes(it, boxes[it.scene_id]) for it in ds.items]
    ds.items = items
    write_dataset(ds, out)

    if a.no_gates:
        print(f"wrote {out} without validation")
        return 0

    print("[4/4] validating ...")
    scenes = {sc.scene_id: sc for sc in ds.scenes}
    extra = [(fn.__name__.removeprefix("check_"), fn) for fn in RENDER_GATES]
    report = validate_dataset(items, scenes, images_dir=images, extra_gates=extra)
    report.write(out)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out / "validation_report.md", a.report)

    print(f"\naccepted {report.n_accepted}/{report.total} items  ({time.time() - t0:.0f}s total)")
    for g, s in report.gate_stats.items():
        print(f"  {g:<22} evaluated {s['evaluated']:>5}  passed {s['passed']:>5}  skipped {s['skipped']:>5}")
    if report.balance and not report.balance.passed:
        print("BALANCE FLAGGED:", *report.balance.problems, sep="\n  ")
    print(f"report: {a.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
