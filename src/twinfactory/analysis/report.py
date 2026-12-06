"""Assemble results/analysis_report.md from the metric tables. Every number comes from the frame;
nothing is typed by hand, and all claims are phrased as what THIS dataset shows."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from twinfactory.analysis import metrics as M
from twinfactory.analysis.figures import make_all
from twinfactory.analysis.frame import BLIND


def _md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    if df is None or df.empty:
        return "_no data_\n"
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else (f"{v:.1%}" if _is_rate(c) else f"{v:.3g}"))
    cols = list(d.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


_RATE = ("accuracy", "acc", "ci_lo", "ci_hi", "boot_", "pair_", "flip_fail", "base_acc", "twin_acc", "graph_read",
         "mean_links", "mean_conf", "image_minus", "delta", "wrong_share", "acc_when")


def _is_rate(c: str) -> bool:
    return any(c.startswith(p) or c == p for p in _RATE)


def build_report(df: pd.DataFrame, fig_dir: str | Path, rel_fig: str = "figures") -> str:
    figs = make_all(df, fig_dir)
    models = sorted(df["model"].unique())
    variants = sorted(df["variant"].unique())
    n_items = df.loc[~df["is_twin"], "item_id"].nunique()
    out = ["# Evaluation analysis", "",
           f"Models: {', '.join(models)}. Prompt variants: {', '.join(variants)}. "
           f"{n_items} original items; {int(df['is_twin'].sum() / max(1, len(models) * len(variants)))} twin items per model and variant. "
           "Answers are graded by exact match against code-computed references; no model grades another.", ""]

    def fig(name, caption):
        if name in figs:
            out.extend([f"![{caption}]({rel_fig}/{figs[name].name})", f"*{caption}*", ""])

    out += ["## 1. Leaderboard", "", _md(M.leaderboard(df)), "boot_lo/boot_hi: bootstrap over scenes (questions on one image are not independent).", ""]
    fig("leaderboard", "Accuracy per model with 95% CI")
    if len(models) > 1:
        out += ["### Are differences between models real?", "", "Exact McNemar test on items both models answered.", "",
                _md(M.pairwise_significance(df)), ""]

    out += ["## 2. Strengths and weaknesses by task", ""]
    fig("heatmap", "Accuracy by task type and model")
    sw = M.strengths_weaknesses(df)
    for m, d in sw.items():
        w = ", ".join(f"{t} ({a:.0%}, n={int(n)})" for t, a, n in d["weakest"])
        s = ", ".join(f"{t} ({a:.0%}, n={int(n)})" for t, a, n in d["strongest"])
        out += [f"- **{m}** weakest: {w}. strongest: {s}."]
    out += ["", "### By capability", "", _md(M.accuracy_table(df[(df['variant'] == 'direct') & ~df['is_twin']], ['model', 'capability'])), ""]

    out += ["## 3. Does difficulty scale?", "", _md(M.accuracy_table(df[(df['variant'] == 'direct') & ~df['is_twin']], ['model', 'size'])), ""]
    fig("scaling", "Accuracy vs number of nodes")

    tw = M.twin_consistency(df)
    out += ["## 4. Twin test: does the model look at the picture?", "",
            "Each twin pair differs by one edit and the reference answer flips. `pair_acc` = both right; "
            "`flip_fail` = identical answers to both images, which is what ignoring the image looks like.", "", _md(tw), ""]
    fig("twins", "Twin consistency")

    bg = M.blind_gap(df)
    out += ["## 5. How much is the image worth?", ""]
    if bg.empty:
        out += [f"_No `{BLIND}` runs in this results set; add `--variants direct,blind` to measure the text-only gap._", ""]
    else:
        out += ["Image accuracy minus text-only accuracy per task. Near zero means the task is solvable without the picture.", "", _md(bg), ""]

    out += ["## 6. Perception versus reasoning", ""]
    pr = M.perception_vs_reasoning(df)
    if pr.empty:
        out += ["_No `enumerate` runs; add `--variants direct,enumerate` to separate misreading the graph from reasoning about it._", ""]
    else:
        out += ["In the `enumerate` variant the model first lists every link it sees; that list is scored against the true edge list.", "", _md(pr), ""]
        fig("perception", "Where wrong answers come from")
    ve = M.variant_effect(df)
    if ve["variant"].nunique() > 1:
        out += ["### Effect of prompting strategy", "", _md(ve[["model", "variant", "n", "accuracy", "delta_vs_direct"]]), ""]

    cs, _ = M.calibration(df)
    out += ["## 7. Calibration", "", _md(cs), ""]
    fig("reliability", "Reliability diagram")

    out += ["## 8. How models fail", "", _md(M.failure_taxonomy(df)), "",
            "## 9. Items most models get wrong (audit these first)", "", _md(M.hardest_items(df)), "",
            "## 10. Cost", "", _md(df.groupby("model").agg(calls=("item_id", "count"), cached=("cached", "sum"),
                                                          in_tokens=("in_tok", "sum"), out_tokens=("out_tok", "sum"),
                                                          cost_usd=("cost_usd", "sum")).reset_index()), "",
            "## Limits of these results", "",
            "- Synthetic network diagrams only; this does not measure performance on real photographed or hand-drawn graphs.",
            "- Prices in `configs/models.yaml` are list prices that the team entered; unpriced models show 0 cost.",
            "- Confidence values are self-reported by the model, not probabilities from the API.",
            "- Differences smaller than the confidence intervals above should not be read as rankings.", ""]
    return "\n".join(out)


def write_report(df: pd.DataFrame, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    text = build_report(df, out_dir / "figures")
    p = out_dir / "analysis_report.md"
    p.write_text(text, encoding="utf-8")
    return p
