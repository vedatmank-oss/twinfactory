import asyncio
import json

import httpx
import pytest

from twinfactory.evaluate.adapters import PROVIDERS, build_adapter
from twinfactory.evaluate.adapters.base import ModelError, Prompt, RetryableError, load_image
from twinfactory.evaluate.config import ModelConfig
from twinfactory.evaluate.runner import with_retries

PROMPT = Prompt("SYS", "USER")


@pytest.fixture()
def png(tmp_path):
    from PIL import Image

    p = tmp_path / "a.png"
    Image.new("RGB", (40, 30), "white").save(p)
    return p


def cfg(provider, **kw):
    base = dict(name="m", provider=provider, model_id="mid", api_key_env="K")
    base.update(kw)
    return ModelConfig(**base)


def make(provider, handler, monkeypatch, **kw):
    monkeypatch.setenv("K", "secret-key")
    return build_adapter(cfg(provider, **kw), transport=httpx.MockTransport(handler))


def run(coro):
    return asyncio.run(coro)


def test_load_image(png):
    img = load_image(png)
    assert (img.width, img.height, img.mime) == (40, 30, "image/png") and len(img.sha256) == 64


def test_anthropic_request_and_parse(png, monkeypatch):
    seen = {}

    def handler(req):
        seen["h"], seen["b"], seen["url"] = req.headers, json.loads(req.content), str(req.url)
        return httpx.Response(200, json={"content": [{"type": "text", "text": '{"answer": 1}'}],
                                         "usage": {"input_tokens": 11, "output_tokens": 3},
                                         "stop_reason": "end_turn"})
    ad = make("anthropic", handler, monkeypatch)
    r = run(ad.complete(PROMPT, load_image(png), max_tokens=50, temperature=0.0))
    assert (r.text, r.input_tokens, r.output_tokens, r.finish_reason) == ('{"answer": 1}', 11, 3, "end_turn")
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["h"]["x-api-key"] == "secret-key" and seen["h"]["anthropic-version"] == "2023-06-01"
    b = seen["b"]
    assert b["model"] == "mid" and b["system"] == "SYS" and b["max_tokens"] == 50 and b["temperature"] == 0.0
    blocks = b["messages"][0]["content"]
    assert blocks[0]["type"] == "image" and blocks[0]["source"]["media_type"] == "image/png"
    assert blocks[1] == {"type": "text", "text": "USER"}


def test_anthropic_without_image_and_without_temperature(monkeypatch):
    seen = {}

    def handler(req):
        seen["b"] = json.loads(req.content)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "x"}]})
    ad = make("anthropic", handler, monkeypatch, send_temperature=False)
    run(ad.complete(PROMPT, None, max_tokens=5, temperature=0.0))
    assert "temperature" not in seen["b"]
    assert [c["type"] for c in seen["b"]["messages"][0]["content"]] == ["text"]


def test_openai_request_and_parse(png, monkeypatch):
    seen = {}

    def handler(req):
        seen["h"], seen["b"], seen["url"] = req.headers, json.loads(req.content), str(req.url)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 7, "completion_tokens": 2}})
    ad = make("openai", handler, monkeypatch)
    r = run(ad.complete(PROMPT, load_image(png), max_tokens=64, temperature=0.0))
    assert (r.text, r.input_tokens, r.output_tokens, r.finish_reason) == ("hi", 7, 2, "stop")
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["h"]["authorization"] == "Bearer secret-key"
    b = seen["b"]
    assert b["max_completion_tokens"] == 64 and "max_tokens" not in b
    assert b["messages"][0] == {"role": "system", "content": "SYS"}
    parts = b["messages"][1]["content"]
    assert parts[0]["type"] == "text" and parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_openai_compat_uses_base_url_and_max_tokens(png, monkeypatch):
    seen = {}

    def handler(req):
        seen["url"], seen["b"], seen["h"] = str(req.url), json.loads(req.content), req.headers
        return httpx.Response(200, json={"choices": [{"message": {"content": [{"type": "text", "text": "ok"}]}}]})
    ad = build_adapter(cfg("openai_compat", base_url="http://localhost:8000/v1/", api_key_env=None),
                       transport=httpx.MockTransport(handler))
    r = run(ad.complete(PROMPT, load_image(png), max_tokens=9, temperature=0.0))
    assert r.text == "ok" and seen["url"] == "http://localhost:8000/v1/chat/completions"
    assert seen["b"]["max_tokens"] == 9 and "authorization" not in seen["h"]
    with pytest.raises(ValueError):
        run(build_adapter(cfg("openai_compat", api_key_env=None)).complete(PROMPT, None, max_tokens=1, temperature=0))


def test_gemini_request_and_parse(png, monkeypatch):
    seen = {}

    def handler(req):
        seen["h"], seen["b"], seen["url"] = req.headers, json.loads(req.content), str(req.url)
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "think", "thought": True}, {"text": '{"answer": 2}'}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 4, "thoughtsTokenCount": 6}})
    ad = make("gemini", handler, monkeypatch)
    r = run(ad.complete(PROMPT, load_image(png), max_tokens=80, temperature=0.0))
    assert r.text == '{"answer": 2}' and (r.input_tokens, r.output_tokens, r.finish_reason) == (20, 10, "STOP")
    assert seen["url"].endswith("/models/mid:generateContent") and seen["h"]["x-goog-api-key"] == "secret-key"
    b = seen["b"]
    assert b["generationConfig"]["maxOutputTokens"] == 80
    assert b["contents"][0]["parts"][0]["inline_data"]["mime_type"] == "image/png"
    assert b["systemInstruction"]["parts"][0]["text"] == "SYS"


def test_gemini_blocked_prompt_is_a_response_not_a_crash(monkeypatch):
    def handler(req):
        return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
    ad = make("gemini", handler, monkeypatch)
    r = run(ad.complete(PROMPT, None, max_tokens=5, temperature=0))
    assert r.text == "" and r.finish_reason == "blocked:SAFETY"


@pytest.mark.parametrize("status,retryable", [(429, True), (500, True), (503, True), (529, True), (408, True),
                                              (400, False), (401, False), (404, False)])
def test_error_classification(status, retryable, monkeypatch):
    def handler(req):
        return httpx.Response(status, json={"error": "boom"}, headers={"retry-after": "2"})
    ad = make("openai", handler, monkeypatch)
    exc = RetryableError if retryable else ModelError
    with pytest.raises(exc) as ei:
        run(ad.complete(PROMPT, None, max_tokens=5, temperature=0))
    assert isinstance(ei.value, RetryableError) == retryable
    assert "secret-key" not in str(ei.value)
    if retryable:
        assert ei.value.retry_after == 2.0


def test_network_and_timeout_errors_are_retryable(monkeypatch):
    def handler(req):
        raise httpx.ConnectTimeout("slow")
    with pytest.raises(RetryableError):
        run(make("anthropic", handler, monkeypatch).complete(PROMPT, None, max_tokens=5, temperature=0))

    def handler2(req):
        raise httpx.ConnectError("down")
    with pytest.raises(RetryableError):
        run(make("anthropic", handler2, monkeypatch).complete(PROMPT, None, max_tokens=5, temperature=0))


def test_malformed_success_bodies_raise_model_error(monkeypatch):
    for provider, body in [("anthropic", {"nope": 1}), ("openai", {"choices": []}), ("gemini", {"x": 1})]:
        ad = make(provider, lambda req, b=body: httpx.Response(200, json=b), monkeypatch)
        with pytest.raises(ModelError):
            run(ad.complete(PROMPT, None, max_tokens=5, temperature=0))


def test_build_adapter_guards(monkeypatch):
    monkeypatch.delenv("K", raising=False)
    with pytest.raises(ValueError, match="not set"):
        build_adapter(cfg("anthropic"))
    with pytest.raises(ValueError, match="placeholder"):
        build_adapter(cfg("openai", model_id="REPLACE_WITH_MODEL_ID"))
    assert set(PROVIDERS) == {"anthropic", "openai", "gemini", "openai_compat"}


def test_with_retries_backoff_and_retry_after():
    sleeps, calls = [], {"n": 0}

    async def fake_sleep(s):
        sleeps.append(s)

    async def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RetryableError("429", retry_after=None)
        return "ok"
    v, attempts = run(with_retries(flaky, max_retries=5, base=1.0, cap=30, sleep=fake_sleep))
    assert (v, attempts) == ("ok", 3) and len(sleeps) == 2 and sleeps[1] > sleeps[0]

    async def always():
        raise RetryableError("x", retry_after=0)
    with pytest.raises(RetryableError):
        run(with_retries(always, max_retries=2, base=1, cap=5, sleep=fake_sleep))

    async def fatal():
        raise ModelError("bad")
    with pytest.raises(ModelError):
        run(with_retries(fatal, max_retries=5, base=1, cap=5, sleep=fake_sleep))
