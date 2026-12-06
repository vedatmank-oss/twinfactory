"""OpenAI Chat Completions adapter (also the base of the OpenAI-compatible adapter)."""
from __future__ import annotations

from twinfactory.evaluate.adapters.base import (
    AdapterResponse, HttpAdapter, ImageData, ModelError, Prompt,
)

DEFAULT_BASE = "https://api.openai.com/v1"


class OpenAIAdapter(HttpAdapter):
    default_token_param = "max_completion_tokens"

    def _base(self) -> str:
        return (self.cfg.base_url or DEFAULT_BASE).rstrip("/")

    def build_request(self, prompt: Prompt, image: ImageData | None, max_tokens: int, temperature: float):
        user: list[dict] = [{"type": "text", "text": prompt.user}]
        if image is not None:
            user.append({"type": "image_url",
                         "image_url": {"url": f"data:{image.mime};base64,{image.b64}"}})
        body: dict = {
            "model": self.cfg.model_id,
            "messages": [{"role": "system", "content": prompt.system},
                         {"role": "user", "content": user}],
            (self.cfg.token_param or self.default_token_param): max_tokens,
        }
        if self.cfg.send_temperature:
            body["temperature"] = temperature
        headers = {"content-type": "application/json"}
        if self._api_key:
            headers["authorization"] = f"Bearer {self._api_key}"
        return f"{self._base()}/chat/completions", headers, body

    @staticmethod
    def parse_response(data: dict) -> AdapterResponse:
        try:
            choice = data["choices"][0]
            content = choice["message"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ModelError("unexpected OpenAI-style response shape") from exc
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        usage = data.get("usage") or {}
        return AdapterResponse(content or "", usage.get("prompt_tokens"), usage.get("completion_tokens"),
                               choice.get("finish_reason"))

    async def complete(self, prompt, image, *, max_tokens, temperature):
        url, headers, body = self.build_request(prompt, image, max_tokens, temperature)
        return self.parse_response(await self._post(url, headers, body))
