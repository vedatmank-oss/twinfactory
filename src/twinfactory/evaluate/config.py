"""Model configuration (configs/models.yaml). API keys come from environment variables only."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from twinfactory.utils.io import load_yaml

PLACEHOLDER = "REPLACE_WITH_MODEL_ID"


class ModelConfig(BaseModel):
    name: str                                   # key used in results (stable, human readable)
    provider: Literal["anthropic", "openai", "gemini", "openai_compat"]
    model_id: str                               # the provider's model identifier
    api_key_env: str | None = None              # NAME of the env var holding the key
    base_url: str | None = None                 # required for openai_compat
    enabled: bool = True
    max_concurrency: int = 4
    max_tokens: int | None = None               # raise for reasoning models (hidden thinking counts)
    temperature: float | None = None
    send_temperature: bool = True               # some reasoning models reject a temperature
    token_param: str | None = None              # "max_tokens" | "max_completion_tokens"
    timeout_s: float = 120.0
    price_in_per_mtok: float | None = None      # USD per 1M input tokens (fill from provider pricing)
    price_out_per_mtok: float | None = None


class BlindBaselineConfig(BaseModel):
    model: str                                  # name of a model in `models`
    alpha: float = 0.01
    margin: float = 0.10
    min_n: int = 20
    policy: Literal["non_bool", "all", "none"] = "non_bool"


class ModelsFile(BaseModel):
    defaults: dict = Field(default_factory=dict)
    models: list[ModelConfig]
    blind_baseline: BlindBaselineConfig | None = None

    def enabled(self) -> list[ModelConfig]:
        return [m for m in self.models if m.enabled]

    def get(self, name: str) -> ModelConfig:
        for m in self.models:
            if m.name == name:
                return m
        raise KeyError(f"no model named {name!r} in config")


def load_models(path: str | Path) -> ModelsFile:
    raw = load_yaml(path)
    defaults = raw.get("defaults", {}) or {}
    models = [{**defaults, **m} for m in raw.get("models", [])]
    names = [m["name"] for m in models]
    if len(set(names)) != len(names):
        raise ValueError("duplicate model names in config")
    return ModelsFile(defaults=defaults, models=models, blind_baseline=raw.get("blind_baseline"))
