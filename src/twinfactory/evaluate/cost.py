"""Token pricing lookup, per-call cost calculation, and batch budget estimation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ModelPricing(BaseModel):
    """Configuration and per-1M-token pricing for a single model."""

    name: str
    provider: str = ""
    model_id: str = ""
    input_per_1m: float = 0.0
    output_per_1m: float = 0.0
    max_concurrency: int = 8


class UsageTotals(BaseModel):
    """Cumulative live API usage for one model."""

    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0


class CostLedger:
    """Tracks model token pricing and cumulative evaluation spend."""

    def __init__(self, pricing: dict[str, ModelPricing] | None = None) -> None:
        self._pricing: dict[str, ModelPricing] = dict(pricing or {})
        self._usage: dict[str, UsageTotals] = {}

    @classmethod
    def from_yaml(cls, config_path: Path) -> CostLedger:
        """Load model pricing definitions from ``configs/models.yaml``."""
        if not config_path.exists():
            return cls()
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        models_section: dict[str, Any] = raw.get("models", raw) if isinstance(raw, dict) else {}

        pricing: dict[str, ModelPricing] = {}
        for name, cfg in models_section.items():
            if not isinstance(cfg, dict):
                continue
            entry = ModelPricing(
                name=name,
                provider=str(cfg.get("provider", "")),
                model_id=str(cfg.get("model_id", name)),
                input_per_1m=float(cfg.get("input_per_1m", 0.0)),
                output_per_1m=float(cfg.get("output_per_1m", 0.0)),
                max_concurrency=int(cfg.get("max_concurrency", 8)),
            )
            pricing[name] = entry
            if entry.model_id and entry.model_id != name:
                pricing[entry.model_id] = entry
        return cls(pricing)

    def get_pricing(self, model: str) -> ModelPricing:
        """Return pricing entry for a model name or ID, defaulting to zero cost."""
        return self._pricing.get(model, ModelPricing(name=model, model_id=model))

    def calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Compute USD cost for a single model call."""
        spec = self.get_pricing(model)
        return (input_tokens * spec.input_per_1m + output_tokens * spec.output_per_1m) / 1_000_000.0

    def record(
        self,
        model: str,
        *,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cached: bool,
        cost_usd: float | None = None,
    ) -> float:
        """Record a call in the ledger and return the attributed USD cost."""
        totals = self._usage.setdefault(model, UsageTotals())
        if cached:
            totals.cache_hits += 1
            return 0.0

        attributed_cost = (
            cost_usd
            if cost_usd is not None
            else self.calculate_cost(model, input_tokens, output_tokens)
        )
        totals.calls += 1
        totals.input_tokens += input_tokens
        totals.output_tokens += output_tokens
        totals.total_cost_usd += attributed_cost
        totals.total_latency_ms += latency_ms
        return attributed_cost

    def summary(self) -> dict[str, UsageTotals]:
        """Return per-model usage totals."""
        return {k: v.model_copy() for k, v in self._usage.items()}

    def total_cost_usd(self) -> float:
        """Return total USD spent across all live calls."""
        return sum(u.total_cost_usd for u in self._usage.values())

    def estimate_batch_cost(
        self,
        *,
        num_items: int,
        models: list[str],
        avg_input_tokens: int = 800,
        avg_output_tokens: int = 120,
        prompt_variants: int = 1,
    ) -> dict[str, float]:
        """Estimate USD cost before launching a pilot or full evaluation run."""
        per_model: dict[str, float] = {}
        total_calls_per_model = num_items * prompt_variants
        for model in models:
            unit = self.calculate_cost(model, avg_input_tokens, avg_output_tokens)
            per_model[model] = unit * total_calls_per_model
        per_model["total"] = sum(per_model.values())
        return per_model
