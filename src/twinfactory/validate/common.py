"""Shared validation types and a tiny exact binomial test (no scipy needed)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class GateResult:
    gate: str
    passed: bool
    reason: str = ""
    details: dict = field(default_factory=dict)

    @staticmethod
    def ok(gate: str, **details) -> "GateResult":
        return GateResult(gate, True, "", details)

    @staticmethod
    def fail(gate: str, reason: str, **details) -> "GateResult":
        return GateResult(gate, False, reason, details)


def binom_sf(k: int, n: int, p: float) -> float:
    """P[X >= k] for X ~ Binomial(n, p), computed in log space (stable for large n)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp, lq = math.log(p), math.log(1.0 - p)
    total = 0.0
    for i in range(k, n + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
    return min(1.0, total)
