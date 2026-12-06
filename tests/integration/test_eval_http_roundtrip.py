"""Real sockets: a local OpenAI-compatible server, the real adapter, the real runner and cache."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

from twinfactory.evaluate.adapters import build_adapter
from twinfactory.evaluate.cache import ResponseCache
from twinfactory.evaluate.config import ModelConfig
from twinfactory.evaluate.runner import run_evaluation
from twinfactory.schemas import QAItem


class Handler(BaseHTTPRequestHandler):
    hits = 0
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        Handler.hits += 1
        Handler.seen.append(body)
        user = body["messages"][1]["content"]
        has_image = any(p.get("type") == "image_url" for p in user)
        text = next(p["text"] for p in user if p["type"] == "text")
        n = int(text.split("Question: Q")[1].split("?")[0])
        reply = {"answer": "yes" if n % 2 == 0 else "no", "confidence": 0.7 if has_image else 0.1}
        out = json.dumps({"choices": [{"message": {"content": json.dumps(reply)}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 50, "completion_tokens": 8}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    Handler.hits, Handler.seen = 0, []
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_full_roundtrip_over_http(server, tmp_path):
    import asyncio

    img = tmp_path / "s.png"
    Image.new("RGB", (50, 50), "white").save(img)
    items = [QAItem(item_id=f"i{n}", scene_id="s", level=2, task_type="is_adjacent", capability="c",
                    question=f"Q{n}?", answer="yes" if n % 2 == 0 else "no", answer_type="bool",
                    meta={"answer_hint": "hint"}) for n in range(6)]
    cfg = ModelConfig(name="local", provider="openai_compat", model_id="m", base_url=server, max_concurrency=3,
                      price_in_per_mtok=1.0, price_out_per_mtok=2.0)
    cache = ResponseCache(":memory:")

    async def go():
        ad = build_adapter(cfg)
        try:
            return await run_evaluation(items, [ad], lambda it: img, cache=cache, out_path=tmp_path / "r.jsonl")
        finally:
            await ad.aclose()
    results, summary = asyncio.run(go())
    assert all(r.error is None and r.correct for r in results), [r.error for r in results]
    assert Handler.hits == 6 and summary.n_called == 6 and summary.spend_usd == pytest.approx(6 * 66e-6)
    assert all(r.confidence == 0.7 for r in results)             # the server saw an image on every call
    assert Handler.seen[0]["max_tokens"] == 256 and "max_completion_tokens" not in Handler.seen[0]

    results2, s2 = asyncio.run(go())                              # second run: all from cache, no HTTP
    assert Handler.hits == 6 and s2.n_cached == 0 and s2.n_resumed == 6   # resumed from the output file
