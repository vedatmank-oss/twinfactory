"""Analyse evaluation results: python scripts/run_analysis.py --data data/final --results results/run.jsonl [...]

Writes results/analysis_report.md, results/figures/*.png and results/frame.csv (one row per
item x model x variant, ready for a notebook or slides)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twinfactory.analysis.frame import build_frame  # noqa: E402
from twinfactory.analysis.report import write_report  # noqa: E402
from twinfactory.evaluate.runner import load_results  # noqa: E402
from twinfactory.utils.dataset import load_dataset_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset dir (scenes.jsonl, twins.jsonl, items)")
    ap.add_argument("--items-file", default="accepted_items.jsonl")
    ap.add_argument("--results", required=True, nargs="+", help="one or more results JSONL files")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    scenes, items, pairs = load_dataset_dir(a.data, a.items_file)
    results = [r for p in a.results for r in load_results(p)]
    df = build_frame(items, scenes, results, pairs)
    if df.empty:
        print("no results matched the items file"); return 1
    Path(a.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(a.out) / "frame.csv", index=False)
    p = write_report(df, a.out)
    print(f"{len(df)} rows -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
