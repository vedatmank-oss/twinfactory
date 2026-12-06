"""Small, dependency-light statistics used by the analysis stage."""
from __future__ import annotations

import math
import random
from collections.abc import Sequence


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion. (nan, nan) when n == 0."""
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cluster_bootstrap_ci(values: Sequence[float], clusters: Sequence[str], n_boot: int = 2000,
                         alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Mean with a bootstrap over clusters (scenes), since questions on one image are not independent."""
    groups: dict[str, list[float]] = {}
    for v, c in zip(values, clusters):
        groups.setdefault(c, []).append(float(v))
    keys = list(groups)
    if len(keys) < 2:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = c = 0
        for _k in keys:
            g = groups[keys[rng.randrange(len(keys))]]
            s += sum(g); c += len(g)
        means.append(s / c)
    means.sort()
    return (means[int(alpha / 2 * n_boot)], means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))])


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log(1 - p)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = A right & B wrong, c = A wrong & B right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.exp(_log_binom_pmf(i, n, 0.5)) for i in range(0, k + 1))
    return min(1.0, 2 * tail)


def ece(conf: Sequence[float], correct: Sequence[bool], bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error and the per-bin table (equal-width bins on [0, 1])."""
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for c, ok in zip(conf, correct):
        buckets[min(bins - 1, int(c * bins))].append((c, ok))
    n = sum(len(b) for b in buckets)
    if n == 0:
        return (math.nan, [])
    total, table = 0.0, []
    for i, b in enumerate(buckets):
        if not b:
            continue
        mc = sum(c for c, _ in b) / len(b)
        acc = sum(1 for _, ok in b if ok) / len(b)
        total += len(b) / n * abs(mc - acc)
        table.append({"bin": f"{i / bins:.1f}-{(i + 1) / bins:.1f}", "n": len(b), "mean_conf": mc, "accuracy": acc})
    return (total, table)
