"""Adapter interface shared by every provider (Task 5).

An adapter turns (Prompt, optional image) into text and token counts. Request building and
response parsing are pure functions so they can be unit-tested without a network.
"""
from __future__ import annotations

import base64
import hashlib
import struct
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import httpx

from twinfactory.evaluate.config import ModelConfig


class ModelError(Exception):
    """A model call failed and retrying will not help (bad request, bad key, bad shape)."""


class RetryableError(ModelError):
    """Transient failure: rate limit, server error, timeout, network trouble."""

    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str


@dataclass(frozen=True)
class ImageData:
    sha256: str
    b64: str
    mime: str
    width: int | None = None
    height: int | None = None


@dataclass
class AdapterResponse:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None


_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


@lru_cache(maxsize=512)
def _load(path: str, mtime_ns: int, size: int) -> ImageData:
    data = Path(path).read_bytes()
    w = h = None
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", data[16:24])
    mime = _MIME.get(Path(path).suffix.lower(), "image/png")
    return ImageData(hashlib.sha256(data).hexdigest(), base64.b64encode(data).decode("ascii"), mime, w, h)


def load_image(path: str | Path) -> ImageData:
    p = Path(path)
    st = p.stat()
    return _load(str(p), st.st_mtime_ns, st.st_size)


def _retry_after(resp: httpx.Response) -> float | None:
    v = resp.headers.get("retry-after")
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


class Adapter(ABC):
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    @property
    def name(self) -> str:
        return self.cfg.name

    @abstractmethod
    async def complete(self, prompt: Prompt, image: ImageData | None, *, max_tokens: int,
                       temperature: float) -> AdapterResponse: ...

    async def aclose(self) -> None:
        return None


class HttpAdapter(Adapter):
    """Adds one shared POST helper with uniform retryable / non-retryable classification."""

    def __init__(self, cfg: ModelConfig, *, transport: httpx.AsyncBaseTransport | None = None,
                 api_key: str | None = None):
        super().__init__(cfg)
        self._api_key = api_key
        self._client = httpx.AsyncClient(timeout=cfg.timeout_s, transport=transport)

    async def _post(self, url: str, headers: dict, payload: dict) -> dict:
        try:
            resp = await self._client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise RetryableError(f"timeout ({type(exc).__name__})") from exc
        except httpx.TransportError as exc:
            raise RetryableError(f"network error ({type(exc).__name__})") from exc
        if resp.status_code == 200:
            try:
                return resp.json()
            except ValueError as exc:
                raise ModelError("response was not valid JSON") from exc
        msg = f"HTTP {resp.status_code}: {resp.text[:300]}"
        if resp.status_code in (408, 429) or resp.status_code >= 500:
            raise RetryableError(msg, retry_after=_retry_after(resp))
        raise ModelError(msg)

    async def aclose(self) -> None:
        await self._client.aclose()
