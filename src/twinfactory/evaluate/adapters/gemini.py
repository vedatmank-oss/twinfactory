"""Google Gemini generateContent adapter."""
from __future__ import annotations

from twinfactory.evaluate.adapters.base import (
    AdapterResponse, HttpAdapter, ImageData, ModelError, Prompt,
)

DEFAULT_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiAdapter(HttpAdapter):
    def build_request(self, prompt: Prompt, image: ImageData | None, max_tokens: int, temperature: float):
        parts: list[dict] = []
        if image is not None:
            parts.append({"inline_data": {"mime_type": image.mime, "data": image.b64}})
        parts.append({"text": prompt.user})
        gen: dict = {"maxOutputTokens": max_tokens}
        if self.cfg.send_temperature:
            gen["temperature"] = temperature
        body = {
            "systemInstruction": {"parts": [{"text": prompt.system}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen,
        }
        base = (self.cfg.base_url or DEFAULT_BASE).rstrip("/")
        headers = {"x-goog-api-key": self._api_key or "", "content-type": "application/json"}
        return f"{base}/models/{self.cfg.model_id}:generateContent", headers, body

    @staticmethod
    def parse_response(data: dict) -> AdapterResponse:
        usage = data.get("usageMetadata") or {}
        out_tok = None
        if usage.get("candidatesTokenCount") is not None or usage.get("thoughtsTokenCount") is not None:
            out_tok = (usage.get("candidatesTokenCount") or 0) + (usage.get("thoughtsTokenCount") or 0)
        cands = data.get("candidates")
        if not cands:   # blocked prompt: a real (empty) response, graded as wrong, not a crash
            reason = (data.get("promptFeedback") or {}).get("blockReason")
            if reason is None and "promptFeedback" not in data:
                raise ModelError("unexpected Gemini response shape")
            return AdapterResponse("", usage.get("promptTokenCount"), out_tok, f"blocked:{reason}")
        cand = cands[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought"))
        return AdapterResponse(text, usage.get("promptTokenCount"), out_tok, cand.get("finishReason"))

    async def complete(self, prompt, image, *, max_tokens, temperature):
        url, headers, body = self.build_request(prompt, image, max_tokens, temperature)
        return self.parse_response(await self._post(url, headers, body))
