"""Statistics that decide whether a speedup is real.

Two T4s share a chassis and no clock control, so a single timing is noise.
Every candidate is timed in interleaved rounds (candidate, baseline, candidate,
...) and the speedup is a bootstrap interval over those rounds. A candidate
ships only when the *lower* bound clears the bar.
"""

from __future__ import annotations

import random
import statistics
from typing import Sequence


def median(xs: Sequence[float]) -> float:
    return statistics.median(xs) if xs else 0.0


def iqr(xs: Sequence[float]) -> float:
    if len(xs) < 4:
        return 0.0
    q = statistics.quantiles(xs, n=4)
    return q[2] - q[0]


def bootstrap_ci(
    xs: Sequence[float], alpha: float = 0.05, n_resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap over the observed values."""
    if not xs:
        return (0.0, 0.0)
    if len(xs) == 1:
        return (xs[0], xs[0])
    rng = random.Random(seed)
    n = len(xs)
    means = []
    for _ in range(n_resamples):
        means.append(statistics.median([xs[rng.randrange(n)] for _ in range(n)]))
    means.sort()
    lo = means[int((alpha / 2) * n_resamples)]
    hi = means[int((1 - alpha / 2) * n_resamples) - 1]
    return (lo, hi)


def decide(
    speedups: Sequence[float],
    min_speedup: float,
    require_ci: bool = True,
    seed: int = 0,
) -> tuple[bool, float, float, float]:
    """Return (passes, median, lo, hi).

    ``speedups`` are per-round candidate/baseline ratios, so 1.0 means "same
    speed". The gate is deliberately conservative: the point of the loop is to
    reject fake wins, not to collect them.
    """
    med = median(speedups)
    lo, hi = bootstrap_ci(speedups, seed=seed)
    if require_ci:
        passes = lo >= min_speedup
    else:
        passes = med >= min_speedup
    return (passes, med, lo, hi)


def stable(xs: Sequence[float], max_rel_iqr: float = 0.10, floor_ms: float = 0.005) -> bool:
    """True when the timings are tight enough to compare against.

    ``floor_ms`` is instrument resolution, not a loosened bar: at a 20 us
    kernel, CUDA event granularity and launch jitter alone exceed 10% of the
    measurement, and a single clock hiccup in five samples would otherwise
    condemn a perfectly good task.
    """
    m = median(xs)
    if m <= 0:
        return False
    return iqr(xs) <= max_rel_iqr * m + floor_ms
