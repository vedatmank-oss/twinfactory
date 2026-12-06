"""All reported analyses. Each function takes the frame from `build_frame` and returns a DataFrame
(or a dict) that the report renders directly. No model is called here."""
from __future__ import annotations

import math

import pandas as pd

from twinfactory.analysis.frame import BLIND
from twinfactory.analysis.stats import cluster_bootstrap_ci, ece, mcnemar_exact, wilson


def _ans(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["answered"]]


def accuracy_table(df: pd.DataFrame, by: list[str], min_n: int = 1, boot: bool = False) -> pd.DataFrame:
    """Accuracy with Wilson CI (and optionally a scene-cluster bootstrap CI) per group.
    Unparseable replies count as wrong; failed API calls are excluded and reported as `errors`."""
    out = []
    for key, g in df.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        a = _ans(g)
        n, k = len(a), int(a["correct"].sum())
        if n < min_n:
            continue
        lo, hi = wilson(k, n)
        row = dict(zip(by, key)) | {"n": n, "correct": k, "accuracy": k / n if n else math.nan,
                                    "ci_lo": lo, "ci_hi": hi, "errors": int((~g["answered"]).sum()),
                                    "format_fail": int((a["format_ok"] == False).sum())}  # noqa: E712
        if boot and n >= 2:
            row["boot_lo"], row["boot_hi"] = cluster_bootstrap_ci(a["correct"].tolist(), a["scene_id"].tolist())
        out.append(row)
    return pd.DataFrame(out)


def leaderboard(df: pd.DataFrame, variant: str = "direct") -> pd.DataFrame:
    d = df[(df["variant"] == variant) & (~df["is_twin"])]
    t = accuracy_table(d, ["model"], boot=True)
    cost = df.groupby("model")["cost_usd"].sum(min_count=1).rename("cost_usd")
    lat = df.groupby("model")["latency_s"].median().rename("median_latency_s")
    return t.merge(cost, on="model", how="left").merge(lat, on="model", how="left").sort_values("accuracy", ascending=False)


def pairwise_significance(df: pd.DataFrame, variant: str = "direct") -> pd.DataFrame:
    """Exact McNemar test between every pair of models on the items both answered."""
    d = _ans(df[df["variant"] == variant])
    wide = d.pivot_table(index="item_id", columns="model", values="correct", aggfunc="first")
    rows = []
    models = list(wide.columns)
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            both = wide[[a, b]].dropna()
            ba = int(((both[a] == 1) & (both[b] == 0)).sum())
            ab = int(((both[a] == 0) & (both[b] == 1)).sum())
            rows.append({"model_a": a, "model_b": b, "n_common": len(both), "a_only_right": ba,
                         "b_only_right": ab, "p_value": mcnemar_exact(ba, ab)})
    return pd.DataFrame(rows)


def twin_consistency(df: pd.DataFrame, variant: str = "direct") -> pd.DataFrame:
    """Per model, over twin pairs where BOTH halves were answered:
    * pair_acc      both halves right (the headline: it cannot be reached by ignoring the image)
    * flip_fail     the model gave the SAME answer to both (it did not notice the edit)
    * base_only / twin_only  right on exactly one half
    A model that ignores the picture and guesses a prior gets flip_fail ~ 1."""
    d = _ans(df[(df["variant"] == variant) & df["pair_id"].notna()])
    rows = []
    for model, g in d.groupby("model"):
        base = g[~g["is_twin"]].set_index("pair_id")
        twin = g[g["is_twin"]].set_index("pair_id")
        ids = base.index.intersection(twin.index)
        if len(ids) == 0:
            continue
        b, t = base.loc[ids], twin.loc[ids]
        both = int(((b["correct"] == 1) & (t["correct"] == 1)).sum())
        same = int((b["pred"] == t["pred"]).sum())
        n = len(ids)
        lo, hi = wilson(both, n)
        rows.append({"model": model, "pairs": n, "base_acc": b["correct"].mean(), "twin_acc": t["correct"].mean(),
                     "pair_acc": both / n, "pair_ci_lo": lo, "pair_ci_hi": hi, "flip_fail": same / n,
                     "base_only": int(((b["correct"] == 1) & (t["correct"] == 0)).sum()),
                     "twin_only": int(((b["correct"] == 0) & (t["correct"] == 1)).sum())})
    return pd.DataFrame(rows)


def blind_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Image accuracy minus text-only accuracy per task type, using the blind variant when it exists.
    A small gap means the task is solvable (or guessable) without the picture."""
    img = accuracy_table(df[(df["variant"] == "direct") & (~df["is_twin"])], ["task_type"]).set_index("task_type")
    bl = df[df["variant"] == BLIND]
    if bl.empty:
        return pd.DataFrame()
    txt = accuracy_table(bl[~bl["is_twin"]], ["task_type"]).set_index("task_type")
    j = img[["n", "accuracy"]].join(txt[["accuracy"]], rsuffix="_blind", how="inner")
    j["image_minus_blind"] = j["accuracy"] - j["accuracy_blind"]
    return j.reset_index().sort_values("image_minus_blind")


def variant_effect(df: pd.DataFrame) -> pd.DataFrame:
    """Does reasoning (cot) or explicit link listing (enumerate) change accuracy, per model?"""
    d = df[~df["is_twin"] & (df["variant"] != BLIND)]
    t = accuracy_table(d, ["model", "variant"])
    base = t[t["variant"] == "direct"].set_index("model")["accuracy"]
    t["delta_vs_direct"] = t.apply(lambda r: r["accuracy"] - base.get(r["model"], math.nan), axis=1)
    return t


def perception_vs_reasoning(df: pd.DataFrame) -> pd.DataFrame:
    """From the `enumerate` variant: how well the model READ the graph (links_f1) versus whether it
    then answered right. Splits errors into perception failures (links wrong) and reasoning failures
    (links perfect, answer still wrong)."""
    d = _ans(df[(df["variant"] == "enumerate") & df["links_f1"].notna()])
    rows = []
    for model, g in d.groupby("model"):
        perfect = g["links_f1"] >= 0.999
        wrong = g["correct"] == 0
        rows.append({"model": model, "n": len(g), "mean_links_f1": g["links_f1"].mean(),
                     "mean_links_precision": g["links_precision"].mean(), "mean_links_recall": g["links_recall"].mean(),
                     "graph_read_perfectly": perfect.mean(),
                     "acc_when_read_perfectly": g[perfect]["correct"].mean() if perfect.any() else math.nan,
                     "acc_when_read_wrongly": g[~perfect]["correct"].mean() if (~perfect).any() else math.nan,
                     "errors_perception": int((wrong & ~perfect).sum()), "errors_reasoning": int((wrong & perfect).sum())})
    return pd.DataFrame(rows)


def scaling(df: pd.DataFrame, variant: str = "direct") -> pd.DataFrame:
    """Accuracy against graph size (the difficulty knob), per model."""
    d = df[(df["variant"] == variant) & (~df["is_twin"])].copy()
    d["n_nodes"] = pd.to_numeric(d["n_nodes"], errors="coerce")
    return accuracy_table(d.dropna(subset=["n_nodes"]), ["model", "n_nodes"])


def calibration(df: pd.DataFrame, variant: str = "direct") -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """ECE per model plus reliability tables. Models that give no confidence are skipped."""
    d = _ans(df[(df["variant"] == variant) & df["confidence"].notna()])
    summary, tables = [], {}
    for model, g in d.groupby("model"):
        e, tab = ece(g["confidence"].tolist(), (g["correct"] == 1).tolist())
        wrong = g[g["correct"] == 0]
        summary.append({"model": model, "n": len(g), "ece": e, "mean_conf": g["confidence"].mean(),
                        "accuracy": g["correct"].mean(),
                        "mean_conf_when_wrong": wrong["confidence"].mean() if len(wrong) else math.nan})
        tables[model] = pd.DataFrame(tab)
    return pd.DataFrame(summary), tables


def failure_taxonomy(df: pd.DataFrame, variant: str = "direct") -> pd.DataFrame:
    """Every non-correct row gets exactly one category:
    api_error, truncated, no_json, bad_format, off_by_one (int within 1), wrong."""
    d = df[df["variant"] == variant]
    def cat(r):
        if not r["answered"]:
            return "truncated" if r["truncated"] else "api_error"
        if r["correct"] == 1:
            return "ok"
        if r["parse_ok"] is False:
            return "truncated" if r["truncated"] else "no_json"
        if r["format_ok"] is False:
            return "bad_format"
        if r["answer_type"] == "int":
            try:
                if abs(int(r["pred"]) - int(r["gold"])) == 1:
                    return "off_by_one"
            except (TypeError, ValueError):
                pass
        return "wrong"
    d = d.assign(outcome=d.apply(cat, axis=1))
    return d.pivot_table(index="model", columns="outcome", values="item_id", aggfunc="count", fill_value=0).reset_index()


def hardest_items(df: pd.DataFrame, variant: str = "direct", top: int = 15) -> pd.DataFrame:
    """Items answered wrongly by the largest share of models: candidates for the human audit."""
    d = _ans(df[df["variant"] == variant])
    g = d.groupby("item_id").agg(models=("model", "count"), wrong=("correct", lambda s: int((s == 0).sum())),
                                 task_type=("task_type", "first"), gold=("gold", "first"))
    g["wrong_share"] = g["wrong"] / g["models"]
    return g[g["models"] >= 2].sort_values(["wrong_share", "models"], ascending=False).head(top).reset_index()


def strengths_weaknesses(df: pd.DataFrame, variant: str = "direct", min_n: int = 8, k: int = 3) -> dict[str, dict[str, list]]:
    """Per model, the k best and k worst task types (groups with at least min_n answered items)."""
    t = accuracy_table(df[(df["variant"] == variant) & (~df["is_twin"])], ["model", "task_type"], min_n=min_n)
    out = {}
    for model, g in t.groupby("model"):
        g = g.sort_values("accuracy")
        out[model] = {"weakest": g.head(k)[["task_type", "accuracy", "n"]].values.tolist(),
                      "strongest": g.tail(k)[::-1][["task_type", "accuracy", "n"]].values.tolist()}
    return out
