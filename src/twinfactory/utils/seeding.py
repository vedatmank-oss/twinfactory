"""Deterministic seeding helpers. Never use global randomness anywhere in the pipeline."""
from __future__ import annotations

import hashlib
import random


def derive_seed(base: int | str, *tags: object) -> int:
    """Derive a stable 31-bit seed from a base seed and any number of tags."""
    payload = "|".join(str(x) for x in (base, *tags)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31 - 1)


def rng_for(base: int | str, *tags: object) -> random.Random:
    """Return an independent random.Random for (base, tags)."""
    return random.Random(derive_seed(base, *tags))
