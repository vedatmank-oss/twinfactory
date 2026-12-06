"""One flat table joining results, items and scenes: the single input to all analyses."""
from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from twinfactory.schemas import ModelResult, QAItem, SceneSpec, TwinPair

BLIND = "blind"


def _size_bucket(n: int | None) -> str:
    if n is None:
        return "?"
    return "small (<=8)" if n <= 8 else "medium (9-14)" if n <= 14 else "large (15+)"


def build_frame(items: Iterable[QAItem], scenes: dict[str, SceneSpec], results: Iterable[ModelResult],
                pairs: Iterable[TwinPair] = ()) -> pd.DataFrame:
    """Rows = (item, model, variant). Failed API calls (correct is None) are kept with ok=NaN so
    that error rates stay visible, but accuracy is computed only over answered rows."""
    by_item = {i.item_id: i for i in items}
    pair_of: dict[str, str] = {}
    for p in pairs:
        pair_of[p.base_item_id] = p.pair_id
        pair_of[p.twin_item_id] = p.pair_id
    rows = []
    for r in results:
        it = by_item.get(r.item_id)
        if it is None:
            continue
        sc = scenes.get(it.scene_id) or scenes.get(it.scene_id.removesuffix("-tw"))
        k = sc.knobs if sc else {}
        m = r.metrics or {}
        rows.append({
            "item_id": r.item_id, "scene_id": it.scene_id, "model": r.model, "variant": r.prompt_variant,
            "task_type": it.task_type, "capability": it.capability, "level": it.level,
            "answer_type": it.answer_type, "is_twin": it.twin_of is not None,
            "pair_id": pair_of.get(r.item_id),
            "difficulty": k.get("difficulty", it.meta.get("difficulty")),
            "n_nodes": k.get("n_nodes"), "n_edges": k.get("n_edges"), "size": _size_bucket(k.get("n_nodes")),
            "density": k.get("density"), "directed": sc.directed if sc else None,
            "skin": sc.skin if sc else None, "layout": sc.layout if sc else None,
            "answered": r.correct is not None,
            "correct": (float(r.correct) if r.correct is not None else float("nan")),
            "parse_ok": r.parse_ok, "format_ok": r.format_ok, "error": r.error,
            "truncated": (r.finish_reason or "") in ("length", "max_tokens", "MAX_TOKENS"),
            "confidence": r.confidence, "gold": it.answer, "pred": r.parsed,
            "links_f1": m.get("links_f1"), "links_precision": m.get("links_precision"),
            "links_recall": m.get("links_recall"), "f1": m.get("f1"),
            "cost_usd": r.cost_usd, "latency_s": r.latency_s,
            "in_tok": r.input_tokens, "out_tok": r.output_tokens, "cached": r.cached,
        })
    return pd.DataFrame(rows)
