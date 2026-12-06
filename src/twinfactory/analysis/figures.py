"""Matplotlib figures (headless). Each returns the written path, or None when there is no data."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from twinfactory.analysis import metrics as M  # noqa: E402

PALETTE = ["#2a6f97", "#c8553d", "#6a994e", "#8d6b94", "#d4a017", "#4d908e"]


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return p


def leaderboard_fig(df, out: Path):
    t = M.leaderboard(df)
    if t.empty:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 0.7 * len(t) + 1.4))
    y = range(len(t))
    ax.barh(list(y), t["accuracy"], color=PALETTE[0], xerr=[t["accuracy"] - t["ci_lo"], t["ci_hi"] - t["accuracy"]], capsize=3)
    ax.set_yticks(list(y)); ax.set_yticklabels(t["model"]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel("accuracy (95% Wilson CI), original items, direct prompt")
    for i, a in enumerate(t["accuracy"]):
        ax.text(min(a + 0.02, 0.9), i, f"{a:.0%}", va="center", fontsize=9)
    return _save(fig, out, "leaderboard")


def heatmap_fig(df, out: Path):
    t = M.accuracy_table(df[(df["variant"] == "direct") & (~df["is_twin"])], ["model", "task_type"])
    if t.empty:
        return None
    pv = t.pivot(index="task_type", columns="model", values="accuracy")
    order = pv.mean(axis=1).sort_values().index
    pv = pv.loc[order]
    fig, ax = plt.subplots(figsize=(1.3 * len(pv.columns) + 3, 0.34 * len(pv) + 1.5))
    im = ax.imshow(pv.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(pv.columns))); ax.set_xticklabels(pv.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(pv))); ax.set_yticklabels(pv.index)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="accuracy")
    return _save(fig, out, "task_heatmap")


def scaling_fig(df, out: Path):
    t = M.scaling(df)
    if t.empty or t["n_nodes"].nunique() < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (m, g) in enumerate(t.groupby("model")):
        g = g.sort_values("n_nodes")
        ax.plot(g["n_nodes"], g["accuracy"], marker="o", color=PALETTE[i % len(PALETTE)], label=m)
    ax.set_xlabel("number of nodes"); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1); ax.legend(fontsize=8)
    return _save(fig, out, "scaling")


def twin_fig(df, out: Path):
    t = M.twin_consistency(df)
    if t.empty:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = range(len(t)); w = 0.27
    ax.bar([i - w for i in x], t["base_acc"], w, label="base item", color=PALETTE[0])
    ax.bar(list(x), t["pair_acc"], w, label="BOTH twins right", color=PALETTE[2])
    ax.bar([i + w for i in x], t["flip_fail"], w, label="same answer on both (ignored edit)", color=PALETTE[1])
    ax.set_xticks(list(x)); ax.set_xticklabels(t["model"], rotation=20, ha="right"); ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    return _save(fig, out, "twins")


def reliability_fig(df, out: Path):
    _, tabs = M.calibration(df)
    tabs = {k: v for k, v in tabs.items() if len(v)}
    if not tabs:
        return None
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    for i, (m, tab) in enumerate(tabs.items()):
        ax.plot(tab["mean_conf"], tab["accuracy"], marker="o", color=PALETTE[i % len(PALETTE)], label=m)
    ax.set_xlabel("stated confidence"); ax.set_ylabel("accuracy"); ax.legend(fontsize=8)
    return _save(fig, out, "calibration")


def perception_fig(df, out: Path):
    t = M.perception_vs_reasoning(df)
    if t.empty:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = range(len(t)); w = 0.35
    ax.bar([i - w / 2 for i in x], t["errors_perception"], w, label="perception errors (graph misread)", color=PALETTE[1])
    ax.bar([i + w / 2 for i in x], t["errors_reasoning"], w, label="reasoning errors (graph read right)", color=PALETTE[0])
    ax.set_xticks(list(x)); ax.set_xticklabels(t["model"], rotation=20, ha="right"); ax.set_ylabel("wrong answers"); ax.legend(fontsize=8)
    return _save(fig, out, "perception_vs_reasoning")


ALL = [leaderboard_fig, heatmap_fig, scaling_fig, twin_fig, reliability_fig, perception_fig]


def make_all(df, out: str | Path) -> dict[str, Path]:
    out = Path(out)
    res = {}
    for fn in ALL:
        p = fn(df, out)
        if p:
            res[fn.__name__.removesuffix("_fig")] = p
    return res
