"""Anthropic Messages API adapter."""
from __future__ import annotations

from twinfactory.evaluate.adapters.base import (
    AdapterResponse, HttpAdapter, ImageData, ModelError, Prompt,
)

DEFAULT_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"


class AnthropicAdapter(HttpAdapter):
    def build_request(self, prompt: Prompt, image: ImageData | None, max_tokens: int, temperature: float):
        content: list[dict] = []
        if image is not None:
            content.append({"type": "image",
                            "source": {"type": "base64", "media_type": image.mime, "data": image.b64}})
        content.append({"type": "text", "text": prompt.user})
        body: dict = {
            "model": self.cfg.model_id,
            "max_tokens": max_tokens,
            "system": prompt.system,
            "messages": [{"role": "user", "content": content}],
        }
        if self.cfg.send_temperature:
            body["temperature"] = temperature
        headers = {"x-api-key": self._api_key or "", "anthropic-version": API_VERSION,
                   "content-type": "application/json"}
        return (self.cfg.base_url or DEFAULT_URL), headers, body

    @staticmethod
    def parse_response(data: dict) -> AdapterResponse:
        try:
            text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        except (KeyError, TypeError) as exc:
            raise ModelError("unexpected Anthropic response shape") from exc
        usage = data.get("usage") or {}
        return AdapterResponse(text, usage.get("input_tokens"), usage.get("output_tokens"),
                               data.get("stop_reason"))

    async def complete(self, prompt, image, *, max_tokens, temperature):
        url, headers, body = self.build_request(prompt, image, max_tokens, temperature)
        return self.parse_response(await self._post(url, headers, body))
