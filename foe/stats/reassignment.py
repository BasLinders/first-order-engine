"""
Random reassignment of units to arms: how often a test rejects when every difference is chance
(roadmap item A7; design note docs/dev/design/aa-checks.md, section 5).

A test on sums needs only each arm's totals of a few columns, such as (1, y, y^2) per unit. Units
with equal rows are interchangeable, so a row that many units share is reassigned by one
multinomial draw of its count, and only the rest are assigned one by one. The zeros of a revenue
metric are one such row.
"""

from typing import Iterator, Sequence

import numpy as np
from scipy.special import betainc

from foe.stats.distributions import t as t_dist

# A row shared by at least this many units is reassigned by its count.
_SHARED = 8
# Most units assigned one by one in one block, over its reassignments.
_BLOCK = 4_000_000
_MAX_BLOCK_ROWS = 500


def reassigned_sums(columns: np.ndarray, shares: Sequence[float], resamples: int,
                    rng: np.random.Generator) -> Iterator[np.ndarray]:
    """
    Sums per arm of each column of ``columns`` (one row per unit) after every unit is assigned at
    random with probabilities ``shares``. Yields blocks of shape (reassignments, arms, columns),
    ``resamples`` reassignments in all.
    """
    shares = np.asarray(shares, dtype=float)
    distinct, counts = np.unique(np.asarray(
        columns, dtype=float), axis=0, return_counts=True)
    many = counts >= _SHARED
    single = np.repeat(distinct[~many], counts[~many], axis=0)
    total = single.sum(axis=0)
    limits = np.cumsum(shares)[:-1]
    k = shares.size
    block = int(np.clip(_BLOCK // max(len(single), 1), 1, _MAX_BLOCK_ROWS))
    for start in range(0, resamples, block):
        m = min(block, resamples - start)
        out = np.zeros((m, k, distinct.shape[1]))
        for row, n in zip(distinct[many], counts[many]):
            out += rng.multinomial(n, shares, size=m)[:, :, None] * row
        if len(single):
            u, below = rng.random((m, len(single))), 0.0
            for j, limit in enumerate(limits):
                # The sums of the first j + 1 arms together, less those of the first j.
                upto = (u < limit).astype(float) @ single
                out[:, j] += upto - below
                below = upto
            out[:, k - 1] += total - below
        yield out


def welch_p_values(n1, s1, q1, n2, s2, q2) -> np.ndarray:
    """Two-sided p-values of Welch's test from counts, sums and sums of squares, elementwise. 1
    where an arm has fewer than 2 values or neither varies."""
    with np.errstate(divide="ignore", invalid="ignore"):
        m1, m2 = s1 / n1, s2 / n2
        v1 = np.maximum(q1 - s1 * m1, 0.0) / (n1 - 1.0) / n1
        v2 = np.maximum(q2 - s2 * m2, 0.0) / (n2 - 1.0) / n2
        v = v1 + v2
        df = v * v / (v1 * v1 / (n1 - 1.0) + v2 * v2 / (n2 - 1.0))
        p = 2.0 * t_dist.sf(np.abs(m1 - m2) / np.sqrt(v), df)
    return np.where((n1 > 1) & (n2 > 1) & (v > 0), p, 1.0)


def binomial_upper_p(count: int, nobs: int, p: float) -> float:
    """P(X >= count) for X ~ Binomial(nobs, p): the exact one-sided p-value against a rate of at
    most ``p``."""
    return 1.0 if count <= 0 else float(betainc(count, nobs - count + 1, p))


__all__ = ["binomial_upper_p", "reassigned_sums", "welch_p_values"]
