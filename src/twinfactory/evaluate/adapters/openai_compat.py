"""Any OpenAI-compatible server (vLLM, Ollama, OpenRouter, ...). Needs cfg.base_url."""
from __future__ import annotations

from twinfactory.evaluate.adapters.openai import OpenAIAdapter


class OpenAICompatAdapter(OpenAIAdapter):
    default_token_param = "max_tokens"   # what most compatible servers expect

    def _base(self) -> str:
        if not self.cfg.base_url:
            raise ValueError(f"model {self.cfg.name!r}: openai_compat needs base_url")
        return self.cfg.base_url.rstrip("/")
