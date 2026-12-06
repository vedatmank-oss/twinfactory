"""Token, latency and cost accounting, plus a pre-run cost estimate.

Prices come from configs/models.yaml (fill them from each provider's pricing page); when a price
is missing, cost is None (unknown), never a made-up number. The estimate is a planning aid, built
from rough assumptions (4 characters per token, ~750 pixels per image token, fixed output sizes).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable, Iterable

from twinfactory.evaluate.adapters.base import Adapter, ImageData
from twinfactory.evaluate.cache import ResponseCache, make_key
from twinfactory.evaluate.config import ModelConfig
from twinfactory.evaluate.prompts import build_prompt, max_tokens_for
from twinfactory.schemas import QAItem

OUT_TOKENS = {"direct": 40, "blind": 40, "cot": 600, "enumerate": 450}   # assumed average replies
PROBE_EXTRA_OUT = 300


def call_cost(cfg: ModelConfig, input_tokens: int | None, output_tokens: int | None) -> float | None:
    if cfg.price_in_per_mtok is None or cfg.price_out_per_mtok is None:
        return None
    if input_tokens is None or output_tokens is None:
        return None
    return (input_tokens * cfg.price_in_per_mtok + output_tokens * cfg.price_out_per_mtok) / 1_000_000


def est_text_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def est_image_tokens(w: int | None, h: int | None) -> int:
    if not w or not h:
        return 1200
    return min(1600, max(85, math.ceil(w * h / 750)))


def estimate_run(items: Iterable[QAItem], adapters: list[Adapter], variants: Iterable[str],
                 image_fn: Callable[[QAItem], ImageData | None], cache: ResponseCache | None = None,
                 temperature: float = 0.0) -> dict:
    """Plan a run: how many calls are needed (cache hits excluded) and a rough cost per model."""
    per_model: dict[str, dict] = defaultdict(lambda: {"calls": 0, "cached": 0, "in_tok": 0, "out_tok": 0})
    items = list(items)
    for ad in adapters:
        for variant in variants:
            for it in items:
                prompt = build_prompt(it, variant)
                img = None if variant == "blind" else image_fn(it)
                mt = max_tokens_for(it, variant, ad.cfg.max_tokens)
                key = make_key(provider=ad.cfg.provider, model_id=ad.cfg.model_id, base_url=ad.cfg.base_url,
                               variant=variant, prompt=prompt, image_sha=img.sha256 if img else None,
                               temperature=ad.cfg.temperature if ad.cfg.temperature is not None else temperature,
                               max_tokens=mt)
                row = per_model[ad.name]
                if cache is not None and cache.get(key) is not None:
                    row["cached"] += 1
                    continue
                row["calls"] += 1
                row["in_tok"] += est_text_tokens(prompt.system + prompt.user) + (
                    est_image_tokens(img.width, img.height) if img else 0)
                row["out_tok"] += OUT_TOKENS[variant] + (PROBE_EXTRA_OUT if it.answer_type == "edge_list" else 0)
    total = 0.0
    all_priced = True
    by_cfg = {a.name: a.cfg for a in adapters}
    for name, row in per_model.items():
        c = call_cost(by_cfg[name], row["in_tok"], row["out_tok"])
        row["est_cost_usd"] = c
        if c is None:
            all_priced = False
        else:
            total += c
    return {"per_model": dict(per_model), "total_est_cost_usd": total, "all_models_priced": all_priced}
