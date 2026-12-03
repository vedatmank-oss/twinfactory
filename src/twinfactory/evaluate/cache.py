"""Deterministic on-disk response cache and raw response archival."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

try:
    import diskcache  # type: ignore[import-not-found]
except ImportError:
    diskcache = None

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def compute_image_hash(image_path: Path | None) -> str:
    """Compute SHA-256 hex digest of an image file, or ``no_image`` when absent."""
    if image_path is None:
        return "no_image"
    digest = hashlib.sha256()
    with image_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_cache_key(
    *,
    model: str,
    system_prompt: str,
    question: str,
    image_hash: str,
) -> str:
    """Build a deterministic cache key from model, prompts, and image hash."""
    payload = json.dumps(
        {
            "model": model,
            "system_prompt": system_prompt,
            "question": question,
            "image_hash": image_hash,
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class _SqliteStore:
    """Stdlib SQLite fallback when ``diskcache`` is not installed."""

    def __init__(self, db_path: Path) -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self._conn.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value: dict[str, Any]) -> None:
        encoded = json.dumps(value, ensure_ascii=False)
        self._conn.execute(
            "INSERT OR REPLACE INTO kv (key, value) VALUES (?, ?)",
            (key, encoded),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class EvalCache:
    """On-disk response cache keyed by model, prompt, and image hash."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if diskcache is not None:
            self._backend: Any = diskcache.Cache(str(self.cache_dir))
            self._uses_diskcache = True
        else:
            self._backend = _SqliteStore(self.cache_dir / "cache.sqlite3")
            self._uses_diskcache = False

    def get(self, key: str) -> dict[str, Any] | None:
        """Retrieve a cached response dict if present."""
        return self._backend.get(key)

    def set(self, key: str, value: dict[str, Any]) -> None:
        """Persist a response dict under ``key``."""
        self._backend.set(key, value)

    def close(self) -> None:
        """Close underlying storage handles."""
        self._backend.close()

    def __enter__(self) -> EvalCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def save_raw_response(
    raw_dir: Path,
    *,
    item_id: str,
    model: str,
    prompt_variant: str,
    payload: dict[str, Any],
) -> Path:
    """Write a raw model response JSON file on disk for inspection."""
    safe_model = _SAFE_NAME_RE.sub("_", model).strip("_") or "model"
    safe_item = _SAFE_NAME_RE.sub("_", item_id).strip("_") or "item"
    safe_variant = _SAFE_NAME_RE.sub("_", prompt_variant).strip("_") or "default"

    out_dir = Path(raw_dir) / safe_model
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{safe_item}__{safe_variant}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
