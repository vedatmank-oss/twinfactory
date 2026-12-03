"""Unit tests for evaluation cache, cost ledger, and async base adapter."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from twinfactory.evaluate.adapters.base import (
    AdapterResponse,
    BaseModelAdapter,
    MockModelAdapter,
    RetryConfig,
)
from twinfactory.evaluate.cache import EvalCache, compute_image_hash
from twinfactory.evaluate.cost import CostLedger, ModelPricing


class _SlowTrackingAdapter(BaseModelAdapter):
    """Test adapter that tracks peak simultaneous in-flight API calls."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(model="slow-model", provider="test", **kwargs)  # type: ignore[arg-type]
        self.active = 0
        self.peak_active = 0

    async def _call_api(
        self,
        image_path: Path | None,
        question: str,
        system_prompt: str,
    ) -> AdapterResponse:
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        await asyncio.sleep(0.02)
        self.active -= 1
        return AdapterResponse(
            model=self.model,
            provider=self.provider,
            raw_text='{"answer": 4, "confidence": 0.9}',
            latency_ms=20.0,
            input_tokens=500,
            output_tokens=50,
        )


class TestCostLedger(unittest.TestCase):
    def test_loads_yaml_and_estimates_batch_cost(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "models.yaml"
            cfg.write_text(
                "models:\n"
                "  fast-vlm:\n"
                "    provider: openai\n"
                "    model_id: fast-vlm-1\n"
                "    input_per_1m: 1.0\n"
                "    output_per_1m: 4.0\n"
                "    max_concurrency: 4\n",
                encoding="utf-8",
            )
            ledger = CostLedger.from_yaml(cfg)
            # 1000 input ($0.001) + 500 output ($0.002) = $0.003
            self.assertAlmostEqual(ledger.calculate_cost("fast-vlm", 1000, 500), 0.003)

            est = ledger.estimate_batch_cost(
                num_items=100,
                models=["fast-vlm"],
                avg_input_tokens=1000,
                avg_output_tokens=500,
                prompt_variants=2,
            )
            self.assertAlmostEqual(est["fast-vlm"], 0.6)
            self.assertAlmostEqual(est["total"], 0.6)


class TestCacheAndBaseAdapter(unittest.TestCase):
    def test_retries_caches_and_archives_raw_response(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "graph.png"
            img.write_bytes(b"fake-png-bytes-v1")
            raw_dir = root / "raw"

            ledger = CostLedger(
                {
                    "mock-model": ModelPricing(
                        name="mock-model",
                        input_per_1m=2.0,
                        output_per_1m=10.0,
                    )
                }
            )
            with EvalCache(root / "cache") as cache:
                adapter = MockModelAdapter(
                    lambda _p, q, _s: f'{{"answer": "{q}", "confidence": 0.95}}',
                    fail_times=2,
                    cache=cache,
                    cost_ledger=ledger,
                    raw_dir=raw_dir,
                    retry_config=RetryConfig(max_attempts=4, min_wait_s=0.001, max_wait_s=0.005),
                )

                first = asyncio.run(
                    adapter.ask(img, "q1", "sys", item_id="item-001", prompt_variant="strict_json")
                )
                self.assertFalse(first.cached)
                self.assertEqual(adapter.call_count, 1)
                # 100 * $2/1M + 20 * $10/1M = 0.0002 + 0.0002 = 0.0004
                self.assertAlmostEqual(first.cost_usd, 0.0004)

                # Identical second call must hit cache without calling _call_api.
                second = asyncio.run(
                    adapter.ask(img, "q1", "sys", item_id="item-001", prompt_variant="strict_json")
                )
                self.assertTrue(second.cached)
                self.assertEqual(adapter.call_count, 1)
                self.assertEqual(second.cost_usd, 0.0)

                # Changing image bytes changes image hash and invalidates cache.
                img.write_bytes(b"fake-png-bytes-v2")
                third = asyncio.run(
                    adapter.ask(img, "q1", "sys", item_id="item-001", prompt_variant="strict_json")
                )
                self.assertFalse(third.cached)
                self.assertEqual(adapter.call_count, 2)

            summary = ledger.summary()["mock-model"]
            self.assertEqual(summary.calls, 2)
            self.assertEqual(summary.cache_hits, 1)
            self.assertAlmostEqual(ledger.total_cost_usd(), 0.0008)

            archived = raw_dir / "mock-model" / "item-001__strict_json.json"
            self.assertTrue(archived.exists())
            saved = json.loads(archived.read_text(encoding="utf-8"))
            self.assertEqual(saved["item_id"], "item-001")
            self.assertEqual(compute_image_hash(None), "no_image")

    def test_enforces_concurrency_limit_and_text_only_mode(self) -> None:
        async def run_batch() -> int:
            adapter = _SlowTrackingAdapter(max_concurrency=2)
            tasks = [adapter.ask_text(None, f"q{i}", "sys") for i in range(6)]
            results = await asyncio.gather(*tasks)
            self.assertEqual(len(results), 6)
            return adapter.peak_active

        peak = asyncio.run(run_batch())
        self.assertLessEqual(peak, 2)
        self.assertGreaterEqual(peak, 1)


if __name__ == "__main__":
    unittest.main()
