"""Adapter registry: build_adapter(cfg) returns the right adapter, reading the key from the env."""
from __future__ import annotations

import os

import httpx

from twinfactory.evaluate.adapters.anthropic import AnthropicAdapter
from twinfactory.evaluate.adapters.base import (
    Adapter, AdapterResponse, ImageData, ModelError, Prompt, RetryableError, load_image,
)
from twinfactory.evaluate.adapters.gemini import GeminiAdapter
from twinfactory.evaluate.adapters.openai import OpenAIAdapter
from twinfactory.evaluate.adapters.openai_compat import OpenAICompatAdapter
from twinfactory.evaluate.config import PLACEHOLDER, ModelConfig

PROVIDERS = {
    "anthropic": AnthropicAdapter,
    "openai": OpenAIAdapter,
    "gemini": GeminiAdapter,
    "openai_compat": OpenAICompatAdapter,
}


def build_adapter(cfg: ModelConfig, *, transport: httpx.AsyncBaseTransport | None = None) -> Adapter:
    if cfg.model_id == PLACEHOLDER:
        raise ValueError(f"model {cfg.name!r} still has the placeholder model_id; edit configs/models.yaml")
    key = None
    if cfg.api_key_env:
        key = os.environ.get(cfg.api_key_env)
        if not key:
            raise ValueError(f"model {cfg.name!r}: environment variable {cfg.api_key_env} is not set")
    return PROVIDERS[cfg.provider](cfg, transport=transport, api_key=key)


__all__ = [
    "Adapter", "AdapterResponse", "ImageData", "ModelError", "Prompt", "RetryableError",
    "build_adapter", "load_image", "PROVIDERS",
]
