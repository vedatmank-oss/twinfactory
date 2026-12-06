"""Generate scenes, questions, twins and probes (M1 stages) and write JSONL files.

Usage:
    python scripts/make_sample_dataset.py --difficulty medium --n 50 --seed 1 --out data/sample
    python scripts/make_sample_dataset.py --difficulty hard --n 50 --positions spring   # enables L5 crossing tasks

--positions spring is a STAND-IN so the crossing tasks can be exercised before the renderer's
layout exists. Once scene/layout.py provides real positions, pass that function to
generate_dataset(positions_fn=...) instead, so questions match what is actually drawn.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import networkx as nx  # noqa: E402

from twinfactory.scene.generator import load_gen_config  # noqa: E402
from twinfactory.tasks.question_gen import generate_dataset, load_task_mix, write_dataset  # noqa: E402
from twinfactory.utils.seeding import derive_seed  # noqa: E402


def spring_positions(spec):
    G = spec.to_networkx().to_undirected()
    pos = nx.spring_layout(G, seed=derive_seed(spec.seed, "layout"))
    return {k: (float(v[0]), float(v[1])) for k, v in pos.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--difficulty", default="medium")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--positions", choices=["none", "spring"], default="none")
    a = ap.parse_args()

    ds = generate_dataset(
        a.n, load_gen_config(a.difficulty), a.seed, load_task_mix(),
        positions_fn=spring_positions if a.positions == "spring" else None,
    )
    counts = write_dataset(ds, a.out)
    print("wrote", counts, "->", a.out)
    print("items per level:", dict(sorted(collections.Counter(i.level for i in ds.items).items())))
    yn = [i.answer for i in ds.items if i.answer_type == "bool" and not i.twin_of]
    print("yes-share on bool items: %.2f (n=%d)" % (yn.count("yes") / max(1, len(yn)), len(yn)))
    print("twins:", len(ds.pairs))


if __name__ == "__main__":
    main()
