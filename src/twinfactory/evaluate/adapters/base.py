"""Async base adapter with concurrency control, retries, caching, and cost logging."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
from pydantic import BaseModel, Field

from twinfactory.evaluate.cache import (
    EvalCache,
    compute_image_hash,
    make_cache_key,
    save_raw_response,
)
from twinfactory.evaluate.cost import CostLedger

try:
    from tenacity import (  # type: ignore[import-not-found]
        AsyncRetrying,
        retry_if_exception_type,
        stop_after_attempt,
        wait_exponential,
    )
except ImportError:
    AsyncRetrying = None


class RetryableAdapterError(RuntimeError):
    """Raised by provider adapters for transient HTTP or rate-limit errors."""


class RetryConfig(BaseModel):
    """Exponential-backoff retry parameters for model API calls."""

    max_attempts: int = 4
    min_wait_s: float = 0.5
    max_wait_s: float = 10.0


class AdapterResponse(BaseModel):
    """Normalized response returned by any model adapter."""

    model: str
    provider: str
    raw_text: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cached: bool = False
    raw_payload: dict[str, Any] = Field(default_factory=dict)


_RETRYABLE_EXCEPTIONS = (
    RetryableAdapterError,
    httpx.HTTPError,
    TimeoutError,
)


async def _run_with_retries(
    fn: Callable[[], Awaitable[AdapterResponse]],
    cfg: RetryConfig,
) -> AdapterResponse:
    """Execute an async call with exponential backoff via tenacity or stdlib fallback."""
    if AsyncRetrying is not None:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(cfg.max_attempts),
            wait=wait_exponential(min=cfg.min_wait_s, max=cfg.max_wait_s),
            retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
            reraise=True,
        ):
            with attempt:
                return await fn()

    delay = cfg.min_wait_s
    for attempt in range(1, cfg.max_attempts + 1):
        try:
            return await fn()
        except _RETRYABLE_EXCEPTIONS:
            if attempt >= cfg.max_attempts:
                raise
            await asyncio.sleep(min(delay, cfg.max_wait_s))
            delay *= 2
    raise RuntimeError("unreachable retry loop exit")


class BaseModelAdapter(ABC):
    """Base class for all VLM and text-only provider adapters."""

    def __init__(
        self,
        *,
        model: str,
        provider: str,
        max_concurrency: int = 8,
        cache: EvalCache | None = None,
        cost_ledger: CostLedger | None = None,
        raw_dir: Path | None = None,
        retry_config: RetryConfig | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.model = model
        self.provider = provider
        self.max_concurrency = max_concurrency
        self.cache = cache
        self.cost_ledger = cost_ledger
        self.raw_dir = Path(raw_dir) if raw_dir is not None else None
        self.retry_config = retry_config or RetryConfig()
        self._semaphore = asyncio.Semaphore(max_concurrency)

    @abstractmethod
    async def _call_api(
        self,
        image_path: Path | None,
        question: str,
        system_prompt: str,
    ) -> AdapterResponse:
        """Perform the single provider-specific API request."""

    async def ask(
        self,
        image_path: Path | None,
        question: str,
        system_prompt: str,
        *,
        item_id: str = "adhoc",
        prompt_variant: str = "default",
    ) -> AdapterResponse:
        """Query the model with caching, concurrency limit, retries, and raw archival."""
        image_hash = compute_image_hash(image_path)
        cache_key = make_cache_key(
            model=self.model,
            system_prompt=system_prompt,
            question=question,
            image_hash=image_hash,
        )

        if self.cache is not None:
            cached_data = self.cache.get(cache_key)
            if cached_data is not None:
                resp = AdapterResponse.model_validate(cached_data)
                resp = resp.model_copy(update={"cached": True, "cost_usd": 0.0})
                if self.cost_ledger is not None:
                    self.cost_ledger.record(
                        self.model,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        latency_ms=resp.latency_ms,
                        cached=True,
                    )
                return resp

        async with self._semaphore:
            t0 = time.perf_counter()
            resp = await _run_with_retries(
                lambda: self._call_api(image_path, question, system_prompt),
                self.retry_config,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        final_latency = resp.latency_ms if resp.latency_ms > 0 else elapsed_ms
        cost_usd = resp.cost_usd
        if self.cost_ledger is not None:
            cost_usd = self.cost_ledger.record(
                self.model,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                latency_ms=final_latency,
                cached=False,
                cost_usd=resp.cost_usd if resp.cost_usd > 0 else None,
            )

        final_resp = resp.model_copy(
            update={"latency_ms": final_latency, "cost_usd": cost_usd, "cached": False}
        )

        if self.cache is not None:
            self.cache.set(cache_key, final_resp.model_dump())

        if self.raw_dir is not None:
            save_raw_response(
                self.raw_dir,
                item_id=item_id,
                model=self.model,
                prompt_variant=prompt_variant,
                payload={
                    "item_id": item_id,
                    "prompt_variant": prompt_variant,
                    "image_hash": image_hash,
                    "response": final_resp.model_dump(),
                },
            )

        return final_resp

    async def ask_text(
        self,
        image_path: Path | None,
        question: str,
        system_prompt: str,
        *,
        item_id: str = "adhoc",
        prompt_variant: str = "default",
    ) -> str:
        """Convenience wrapper returning only ``raw_text``."""
        resp = await self.ask(
            image_path,
            question,
            system_prompt,
            item_id=item_id,
            prompt_variant=prompt_variant,
        )
        return resp.raw_text


class MockModelAdapter(BaseModelAdapter):
    """Deterministic in-memory adapter for offline testing and CI smoke checks."""

    def __init__(
        self,
        responder: Callable[[Path | None, str, str], str],
        *,
        model: str = "mock-model",
        provider: str = "mock",
        fail_times: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, provider=provider, **kwargs)
        self._responder = responder
        self._remaining_failures = fail_times
        self.call_count = 0

    async def _call_api(
        self,
        image_path: Path | None,
        question: str,
        system_prompt: str,
    ) -> AdapterResponse:
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise RetryableAdapterError("simulated transient failure")
        self.call_count += 1
        text = self._responder(image_path, question, system_prompt)
        return AdapterResponse(
            model=self.model,
            provider=self.provider,
            raw_text=text,
            latency_ms=1.0,
            input_tokens=100,
            output_tokens=20,
            raw_payload={"mock": True, "text": text},
        )
