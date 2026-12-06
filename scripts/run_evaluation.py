"""Evaluate models on a validated dataset. Results append to a JSONL file and can be resumed.

Usage:
    python scripts/run_evaluation.py --data data/sample --images data/sample/images --dry-run
    python scripts/run_evaluation.py --data data/sample --images data/sample/images \
        --variants direct,enumerate --out results/raw/run1.jsonl

--dry-run prints how many calls are needed (cache hits excluded) and a rough cost. Use it first.
Set the API keys named in configs/models.yaml as environment variables; keys are never printed.
Pilot first: --limit 100 (first 100 items), then drop the flag for the full run.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twinfactory.evaluate.adapters import build_adapter, load_image  # noqa: E402
from twinfactory.evaluate.cache import ResponseCache  # noqa: E402
from twinfactory.evaluate.config import load_models  # noqa: E402
from twinfactory.evaluate.cost import estimate_run  # noqa: E402
from twinfactory.evaluate.prompts import VARIANTS  # noqa: E402
from twinfactory.evaluate.runner import RunConfig, run_evaluation  # noqa: E402
from twinfactory.utils.dataset import image_path_for, load_dataset_dir  # noqa: E402


async def amain(a) -> int:
    items_file = a.items_file
    if items_file is None:
        items_file = "accepted_items.jsonl" if (Path(a.data) / "accepted_items.jsonl").exists() else "items.jsonl"
    scenes, items, _ = load_dataset_dir(a.data, items_file)
    if a.limit:
        items = items[: a.limit]
    variants = tuple(v.strip() for v in a.variants.split(",") if v.strip())
    bad = [v for v in variants if v not in VARIANTS or v == "blind"]
    if bad:
        print(f"unknown or unsupported variants: {bad}. choose from direct, cot, enumerate", file=sys.stderr)
        return 2

    mf = load_models(a.models)
    cfgs = mf.enabled()
    if a.only:
        wanted = {n.strip() for n in a.only.split(",")}
        cfgs = [c for c in mf.models if c.name in wanted]
        missing = wanted - {c.name for c in cfgs}
        if missing:
            print(f"unknown model names: {sorted(missing)}", file=sys.stderr)
            return 2
    if not cfgs:
        print("no enabled models in the config", file=sys.stderr)
        return 2
    try:
        adapters = [build_adapter(c) for c in cfgs]
    except ValueError as exc:
        print(f"config problem: {exc}", file=sys.stderr)
        return 2

    images = Path(a.images)
    n_missing = sum(1 for it in items if not image_path_for(images, it.scene_id).exists())
    if n_missing:
        print(f"WARNING: {n_missing}/{len(items)} items have no image in {images}; those jobs will error", file=sys.stderr)

    cache = ResponseCache(a.cache)
    try:
        print(f"{len(items)} items x {len(adapters)} models x {len(variants)} variants "
              f"= {len(items) * len(adapters) * len(variants)} jobs  (items file: {items_file})")
        if a.dry_run:
            def img(it):
                p = image_path_for(images, it.scene_id)
                return load_image(p) if p.exists() else None
            est = estimate_run(items, adapters, variants, img, cache, temperature=0.0)
            print(f"{'model':<24}{'calls':>8}{'cached':>8}{'est in tok':>13}{'est out tok':>13}{'est cost USD':>14}")
            for name, r in est["per_model"].items():
                c = "unknown" if r["est_cost_usd"] is None else f"{r['est_cost_usd']:.2f}"
                print(f"{name:<24}{r['calls']:>8}{r['cached']:>8}{r['in_tok']:>13}{r['out_tok']:>13}{c:>14}")
            if not est["all_models_priced"]:
                print("(some models have no price in the config, so the total is partial)")
            print(f"total estimated cost: ${est['total_est_cost_usd']:.2f}   [rough: 4 chars/token, fixed reply sizes]")
            return 0

        results, s = await run_evaluation(
            items, adapters, lambda it: image_path_for(images, it.scene_id), scenes=scenes, cache=cache,
            config=RunConfig(variants=variants, global_concurrency=a.concurrency), out_path=a.out)
        done = [r for r in results if r.error is None]
        acc = sum(1 for r in done if r.correct) / len(done) if done else float("nan")
        print(f"\nresults: {len(results)}  errors: {s.n_errors}  resumed: {s.n_resumed}  cached: {s.n_cached}  "
              f"called: {s.n_called}  wall: {s.wall_s}s")
        print(f"tokens in/out: {s.input_tokens}/{s.output_tokens}  spend: ${s.spend_usd:.4f}"
              f"{'' if s.spend_complete else '  (partial: some models unpriced)'}")
        print(f"overall accuracy on answered jobs: {acc:.1%}   file: {a.out}")
        return 0 if s.n_errors == 0 else 1
    finally:
        cache.close()
        for ad in adapters:
            await ad.aclose()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sample")
    ap.add_argument("--items-file", default=None, help="default: accepted_items.jsonl if present, else items.jsonl")
    ap.add_argument("--images", default="data/sample/images")
    ap.add_argument("--models", default="configs/models.yaml")
    ap.add_argument("--only", default=None, help="comma-separated model names (overrides 'enabled')")
    ap.add_argument("--variants", default="direct")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/raw/run.jsonl")
    ap.add_argument("--cache", default="cache/responses.sqlite3")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    return asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
