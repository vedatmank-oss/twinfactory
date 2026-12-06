"""Async evaluation runner (Task 5).

For every (item, model, prompt variant) job: build the prompt, check the cache, call the model
with bounded concurrency and retries, parse and grade the reply, and append the ModelResult to a
JSONL file as soon as it finishes. Re-running with the same output file resumes: jobs that
already succeeded are skipped, failed ones are retried.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Iterable, TypeVar

from twinfactory.evaluate.adapters.base import (
    Adapter, AdapterResponse, ImageData, ModelError, RetryableError, load_image,
)
from twinfactory.evaluate.cache import ResponseCache, make_key
from twinfactory.evaluate.cost import call_cost
from twinfactory.evaluate.grader import grade
from twinfactory.evaluate.parser import parse_reply
from twinfactory.evaluate.prompts import VARIANTS, build_prompt, max_tokens_for
from twinfactory.schemas import ModelResult, QAItem, SceneSpec
from twinfactory.utils.io import read_jsonl
from twinfactory.utils.logging import get_logger

log = get_logger("twinfactory.runner")
T = TypeVar("T")


@dataclass
class RunConfig:
    variants: tuple[str, ...] = ("direct",)
    temperature: float = 0.0
    max_retries: int = 5
    backoff_base: float = 1.0
    backoff_cap: float = 30.0
    global_concurrency: int = 16
    progress_every: int = 25


@dataclass
class RunSummary:
    n_jobs: int = 0
    n_resumed: int = 0       # already done in the output file
    n_cached: int = 0        # answered from the response cache (no spend)
    n_called: int = 0        # real model calls made in this run
    n_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    spend_usd: float = 0.0   # list-price cost of this run's real calls (priced models only)
    spend_complete: bool = True   # False if some called model has no price configured
    wall_s: float = 0.0


async def with_retries(fn: Callable[[], Awaitable[T]], *, max_retries: int, base: float, cap: float,
                       sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                       rng: random.Random | None = None) -> tuple[T, int]:
    """Run fn, retrying RetryableError with exponential backoff + jitter. Returns (value, attempts)."""
    rng = rng or random.Random()
    attempt = 0
    while True:
        attempt += 1
        try:
            return await fn(), attempt
        except RetryableError as exc:
            if attempt > max_retries:
                raise
            delay = exc.retry_after if exc.retry_after is not None else min(cap, base * 2 ** (attempt - 1))
            await sleep(min(cap, delay) + rng.uniform(0, 0.25 * max(base, 0.01)))


def load_results(path: str | Path) -> list[ModelResult]:
    """Read a results JSONL; for duplicates the last record wins (a later retry replaces an error)."""
    p = Path(path)
    if not p.exists():
        return []
    latest: dict[tuple[str, str, str], ModelResult] = {}
    for r in read_jsonl(p, ModelResult):
        latest[(r.item_id, r.model, r.prompt_variant)] = r
    return list(latest.values())


async def run_evaluation(
    items: Iterable[QAItem],
    adapters: list[Adapter],
    image_fn: Callable[[QAItem], Path | None],
    *,
    scenes: dict[str, SceneSpec] | None = None,
    cache: ResponseCache | None = None,
    config: RunConfig | None = None,
    out_path: str | Path | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[list[ModelResult], RunSummary]:
    cfg = config or RunConfig()
    for v in cfg.variants:
        if v not in VARIANTS:
            raise ValueError(f"unknown variant {v!r}")
    items = list(items)
    scenes = scenes or {}
    summary = RunSummary()
    t0 = time.perf_counter()

    done: dict[tuple[str, str, str], ModelResult] = {}
    if out_path is not None:
        for r in load_results(out_path):
            if r.error is None:
                done[(r.item_id, r.model, r.prompt_variant)] = r
    out_f = None
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        out_f = open(out_path, "a", encoding="utf-8")

    jobs = [(it, ad, v) for ad in adapters for v in cfg.variants for it in items]
    summary.n_jobs = len(jobs)
    results: dict[tuple[str, str, str], ModelResult] = {}
    todo = []
    for it, ad, v in jobs:
        k = (it.item_id, ad.name, v)
        if k in done:
            results[k] = done[k]
            summary.n_resumed += 1
        else:
            todo.append((it, ad, v))

    global_sem = asyncio.Semaphore(cfg.global_concurrency)
    model_sems = {ad.name: asyncio.Semaphore(max(1, ad.cfg.max_concurrency)) for ad in adapters}
    unpriced: set[str] = set()
    finished = 0

    async def one(it: QAItem, ad: Adapter, variant: str) -> ModelResult:
        prompt = build_prompt(it, variant)
        res = ModelResult(item_id=it.item_id, model=ad.name, prompt_variant=variant,
                          metrics={"model_id": ad.cfg.model_id})
        image: ImageData | None = None
        if variant != "blind":
            path = image_fn(it)
            if path is None or not Path(path).exists():
                res.error = f"image missing for scene {it.scene_id}"
                return res
            image = load_image(path)
        temperature = ad.cfg.temperature if ad.cfg.temperature is not None else cfg.temperature
        max_tokens = max_tokens_for(it, variant, ad.cfg.max_tokens)
        key = make_key(provider=ad.cfg.provider, model_id=ad.cfg.model_id, base_url=ad.cfg.base_url,
                       variant=variant, prompt=prompt, image_sha=image.sha256 if image else None,
                       temperature=temperature, max_tokens=max_tokens)

        resp: AdapterResponse | None = None
        hit = cache.get(key) if cache is not None else None
        if hit is not None:
            resp, res.latency_s = hit
            res.cached = True
            summary.n_cached += 1
        else:
            async with global_sem, model_sems[ad.name]:
                t = time.perf_counter()
                try:
                    resp, attempts = await with_retries(
                        lambda: ad.complete(prompt, image, max_tokens=max_tokens, temperature=temperature),
                        max_retries=cfg.max_retries, base=cfg.backoff_base, cap=cfg.backoff_cap, sleep=sleep)
                except ModelError as exc:
                    res.error = str(exc)[:500]
                    return res
                except Exception as exc:  # never let one bad call kill a long run
                    res.error = f"{type(exc).__name__}: {exc}"[:500]
                    return res
                res.latency_s = round(time.perf_counter() - t, 3)
                res.metrics["attempts"] = attempts
            summary.n_called += 1
            if cache is not None:
                cache.set(key, resp, res.latency_s)

        res.raw = resp.text
        res.finish_reason = resp.finish_reason
        res.input_tokens, res.output_tokens = resp.input_tokens, resp.output_tokens
        res.cost_usd = call_cost(ad.cfg, resp.input_tokens, resp.output_tokens)
        if not res.cached:
            summary.input_tokens += resp.input_tokens or 0
            summary.output_tokens += resp.output_tokens or 0
            if res.cost_usd is None:
                unpriced.add(ad.name)
            else:
                summary.spend_usd += res.cost_usd

        reply = parse_reply(resp.text)
        g = grade(it, reply, scenes.get(it.scene_id))
        res.parse_ok, res.format_ok = reply.parse_ok, g.format_ok
        res.parsed, res.correct, res.confidence = g.parsed, g.correct, reply.confidence
        res.metrics.update(g.metrics)
        return res

    async def runner(job):
        nonlocal finished
        it, ad, v = job
        r = await one(it, ad, v)
        if r.error:
            summary.n_errors += 1
        if out_f is not None:
            out_f.write(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n")
            out_f.flush()
        results[(it.item_id, ad.name, v)] = r
        finished += 1
        if finished % cfg.progress_every == 0 or finished == len(todo):
            log.info("evaluation progress %d/%d (errors %d, cached %d)", finished, len(todo),
                     summary.n_errors, summary.n_cached)

    try:
        await asyncio.gather(*(runner(j) for j in todo))
    finally:
        if out_f is not None:
            out_f.close()

    summary.spend_complete = not unpriced
    summary.wall_s = round(time.perf_counter() - t0, 2)
    order = {(it.item_id, ad.name, v): n for n, (it, ad, v) in enumerate(jobs)}
    return sorted(results.values(), key=lambda r: order[(r.item_id, r.model, r.prompt_variant)]), summary


def run_evaluation_sync(*args, **kwargs) -> tuple[list[ModelResult], RunSummary]:
    return asyncio.run(run_evaluation(*args, **kwargs))
