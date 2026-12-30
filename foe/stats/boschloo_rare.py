"""
Boschloo's exact test of two rates for rare events in arms of any size.

The statistic is Fisher's two-sided p-value. Its p-value is the largest probability, over the common
rate q, of a table with a Fisher p-value at most the observed one. It keeps the level, like
Fisher's test, and is more powerful, because it does not fix the total number of events.

Two choices keep it fast in large arms, where ``BoschlooEngine`` is limited by the arm size:

- q runs over a confidence interval of 1 - GAMMA for the common rate, and GAMMA is added to the
  p-value (Berger & Boos 1994), which keeps the level;
- each binomial is summed over the counts that hold all but WINDOW_TAIL of its probability per
  side, and what is left out is added to the p-value.

The cost depends on the number of events, not on the arm sizes.
"""

import math
from typing import Tuple

import numpy as np
from scipy.special import betaincinv, gammaln, xlog1py, xlogy

GAMMA = 1e-4
WINDOW_TAIL = 1e-10
GRID_POINTS = 400
# Fisher p-values this close (relative) count as ties.
_TIE = 1e-7


def fisher_p_values(events: int, n1: int, n2: int) -> Tuple[int, np.ndarray]:
    """
    Fisher's two-sided p-value of every split of ``events`` over the arms: the smallest possible
    x1, and the p-values for x1 from there up.

    The probabilities come from the ratio of successive terms,
    P(x + 1) / P(x) = (K - x)(n1 - x) / ((x + 1)(n2 - K + x + 1)) with K the events, which stays
    accurate for large arms where differences of log-factorials do not.
    """
    low, high = max(0, events - n2), min(n1, events)
    x = np.arange(low, high, dtype=float)
    steps = np.log((events - x) * (n1 - x)) - np.log((x + 1) * (n2 - events + x + 1))
    log_p = np.concatenate([[0.0], np.cumsum(steps)])
    p = np.exp(log_p - log_p.max())
    p /= p.sum()
    ordered = np.sort(p)
    last = np.searchsorted(ordered, p * (1.0 + _TIE), side="right") - 1
    return low, np.minimum(np.cumsum(ordered)[last], 1.0)


def _window(n: int, q_low: float, q_high: float) -> Tuple[int, int]:
    """Counts outside which a binomial with a rate in [q_low, q_high] has at most WINDOW_TAIL of
    its probability per side (Chernoff's bounds)."""
    room = -math.log(WINDOW_TAIL)
    lower, upper = n * q_low, n * q_high
    return (max(0, math.floor(lower - math.sqrt(2.0 * room * lower))),
            min(n, math.ceil(upper + room / 3 + math.sqrt(room * room / 9 + 2.0 * room * upper))))


def _pmf(x: np.ndarray, n: int, q: np.ndarray) -> np.ndarray:
    """Binomial probabilities, one row per rate."""
    choose = gammaln(n + 1.0) - gammaln(x + 1.0) - gammaln(n - x + 1.0)
    return np.exp(choose + xlogy(x, q[:, None]) + xlog1py(n - x, -q[:, None]))


def boschloo_rare_p(x1: int, n1: int, x2: int, n2: int) -> float:
    """
    Two-sided p-value of equal rates for ``x1`` events among ``n1`` units and ``x2`` among ``n2``.
    Fast when the events, or the units without one, are few.
    """
    if not (0 <= x1 <= n1 and 0 <= x2 <= n2 and n1 > 0 and n2 > 0):
        raise ValueError(f"impossible counts: {x1} of {n1} and {x2} of {n2}.")
    total = n1 + n2
    if 2 * (x1 + x2) > total:  # count the rarer outcome
        x1, x2 = n1 - x1, n2 - x2
    if n1 > n2:  # the smaller arm first: the Fisher p-values are indexed by its count
        x1, n1, x2, n2 = x2, n2, x1, n1
    events = x1 + x2
    if events == 0:
        return 1.0
    low, fisher = fisher_p_values(events, n1, n2)
    observed = float(fisher[x1 - low]) * (1.0 + _TIE)

    q_low = float(betaincinv(events, total - events + 1.0, GAMMA / 2))
    q_high = float(betaincinv(events + 1.0, total - events, 1.0 - GAMMA / 2))
    (a1, b1), (a2, b2) = _window(n1, q_low, q_high), _window(n2, q_low, q_high)
    region = np.zeros((b1 - a1 + 1, b2 - a2 + 1), dtype=float)
    for t in range(a1 + a2, b1 + b2 + 1):
        low, fisher = fisher_p_values(t, n1, n2)
        first, end = max(a1, t - b2, low), min(b1, t - a2, low + fisher.size - 1)
        k = np.arange(first, end + 1)
        region[k - a1, t - k - a2] = fisher[k - low] <= observed
    q = np.linspace(q_low, q_high, GRID_POINTS)
    in_1 = _pmf(np.arange(a1, b1 + 1, dtype=float), n1, q)
    in_2 = _pmf(np.arange(a2, b2 + 1, dtype=float), n2, q)
    size = float(((in_1 @ region) * in_2).sum(axis=1).max())
    return min(1.0, size + GAMMA + 4 * WINDOW_TAIL)


__all__ = ["GAMMA", "boschloo_rare_p", "fisher_p_values"]
