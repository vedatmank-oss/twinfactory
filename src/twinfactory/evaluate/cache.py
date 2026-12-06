"""On-disk response cache (SQLite, stdlib only). Re-running analysis never repeats paid calls.

The key covers everything that can change a model's reply: provider, model id, endpoint,
variant, system+user text, image bytes (sha256), temperature and max_tokens.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

from twinfactory.evaluate.adapters.base import AdapterResponse, Prompt


def make_key(*, provider: str, model_id: str, base_url: str | None, variant: str, prompt: Prompt,
             image_sha: str | None, temperature: float, max_tokens: int) -> str:
    blob = json.dumps(
        [provider, model_id, base_url or "", variant, prompt.system, prompt.user, image_sha or "",
         round(temperature, 6), max_tokens], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, path: str | Path = "cache/responses.sqlite3"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._db.commit()

    def get(self, key: str) -> tuple[AdapterResponse, float | None] | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM responses WHERE key=?", (key,)).fetchone()
        if row is None:
            return None
        d = json.loads(row[0])
        return AdapterResponse(d["text"], d.get("input_tokens"), d.get("output_tokens"),
                               d.get("finish_reason")), d.get("latency_s")

    def set(self, key: str, resp: AdapterResponse, latency_s: float | None) -> None:
        value = json.dumps({"text": resp.text, "input_tokens": resp.input_tokens,
                            "output_tokens": resp.output_tokens, "finish_reason": resp.finish_reason,
                            "latency_s": latency_s})
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO responses (key, value) VALUES (?, ?)", (key, value))
            self._db.commit()

    def __len__(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM responses").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._db.close()
