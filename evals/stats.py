"""Dependency-free interval estimates for evaluation reports."""

from __future__ import annotations

import random
from collections.abc import Sequence
from math import sqrt
from statistics import mean

Z_95 = 1.959963984540054


def wilson_interval(
    successes: int,
    total: int,
    *,
    z: float = Z_95,
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (bounded to [0, 1])."""
    if total <= 0:
        return (0.0, 0.0)
    if successes < 0 or successes > total:
        raise ValueError("successes must be between 0 and total")
    proportion = successes / total
    z_squared = z * z
    denominator = 1.0 + z_squared / total
    center = (proportion + z_squared / (2.0 * total)) / denominator
    margin = (
        z
        * sqrt((proportion * (1.0 - proportion) + z_squared / (4.0 * total)) / total)
        / denominator
    )
    return (max(0.0, center - margin), min(1.0, center + margin))


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values``."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (float(values[0]), float(values[0]))
    if resamples < 1:
        raise ValueError("resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    rng = random.Random(seed)
    sample = [float(value) for value in values]
    count = len(sample)
    means = sorted(mean(rng.choices(sample, k=count)) for _ in range(resamples))
    alpha = (1.0 - confidence) / 2.0
    lower = means[int(alpha * (resamples - 1))]
    upper = means[int((1.0 - alpha) * (resamples - 1))]
    return (float(lower), float(upper))
