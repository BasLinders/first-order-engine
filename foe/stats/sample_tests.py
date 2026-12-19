"""
Tests and intervals on one sample and on paired samples (roadmap item C8.1).

Derivation and evidence: docs/dev/derivations/sample-tests.md.

One rate (x events of n units, H0: p = p0):

- the corrected score Z of Laud (2017), Appendix A.4 (``one_sample_score_z``), and its interval,
  the p0 in (0, 1) with Z(p0) inside the critical values;
- exact (Clopper-Pearson): one-sided p-values P(X >= x) and P(X <= x) under Bin(n, p0), the
  interval from Beta quantiles (NIST e-Handbook section 7.2.4.1);
- mid-p: each one-sided p-value less half the probability of x, and the interval that inverts it.

Paired rates (n pairs, b with the event on the first measurement only, c on the second only;
lambda = p1+ - p+1, estimated by (b - c) / n):

- Tango's score statistic (Tango 1998, as stated by Romano et al. 2013, section 1),
  Z = (b - c - n lambda0) / sqrt(n (2 p21 + lambda0 (1 - lambda0))), with p21 the restricted
  maximum-likelihood estimate of the (no, yes) cell, and its interval; at lambda0 = 0 it is
  McNemar's z = (b - c) / sqrt(b + c);
- exact conditional and mid-p tests of lambda = 0 (Fagerland, Lydersen & Laake 2013, eq. 3-5):
  b given b + c is Bin(b + c, 1/2).

A two-sided p-value is twice the smaller one-sided p-value, at most 1 (Fagerland et al. 2013,
eq. 4).
"""

import math

import numpy as np
from scipy.optimize import brentq

from foe.stats.distributions import beta, binom
from foe.stats.score import one_sample_score_z

_XTOL = 1e-14
_RTOL = 4 * np.finfo(float).eps


def _invert_outward(f, target: float, start: float, end: float) -> float:
    """
    The t between start and end with f(t) = target, f decreasing, searched outward from start
    at end + (start - end) 10**-k, k = 1, 2, ...: near an end the statistic loses its digits, so
    the end is reached only when no closer point crosses the target.
    """
    if start == end:
        return end
    g_in = f(start) - target
    if g_in == 0.0:
        return start
    if (g_in > 0.0) == (end < start):  # already beyond the target at the estimate
        return start
    inner = start
    for k in range(1, 16):
        t = end + (start - end) * 10.0**-k
        if t == end:
            break
        g = f(t) - target
        if g == 0.0:
            return t
        if (g > 0.0) != (g_in > 0.0):
            a, b = min(t, inner), max(t, inner)
            return brentq(lambda u: f(u) - target, a, b, xtol=_XTOL, rtol=_RTOL)
        inner = t
    return end


def _bounds(lower_from, upper_from, z_two: float, z_one: float, alternative: str) -> tuple:
    """Interval at the two-sided critical value, or a one-sided bound at the one-sided one."""
    if alternative == "two-sided":
        return lower_from(z_two), upper_from(z_two)
    if alternative == "greater":
        return lower_from(z_one), None
    return None, upper_from(z_one)


# --------------------------------------------------------------------------------------- #
# One rate
# --------------------------------------------------------------------------------------- #


def rate_score_z(x: float, n: float, p0: float) -> float:
    """The corrected score Z for H0: p = p0 (Laud 2017, Appendix A.4)."""
    return float(one_sample_score_z(x, n, p0))


def rate_score_limit(x: float, n: float, z: float, side: str) -> float:
    """
    The lower (side="lower") or upper limit of the score interval: the p0 with Z(p0) = z or
    Z(p0) = -z, searched outward from x / n. 0 at x = 0 (lower), 1 at x = n (upper).
    """
    start = x / n

    def f(p0):
        return rate_score_z(x, n, p0)

    if side == "lower":
        return 0.0 if x == 0 else _invert_outward(f, z, start, 0.0)
    return 1.0 if x == n else _invert_outward(f, -z, start, 1.0)


def rate_exact_tails(x: float, n: float, p0: float) -> tuple:
    """(P(X >= x), P(X <= x)) under Bin(n, p0)."""
    return float(binom.sf(x - 1, n, p0)), float(binom.cdf(x, n, p0))


def rate_midp_tails(x: float, n: float, p0: float) -> tuple:
    """The exact tails, each less half the probability of x."""
    upper, lower = rate_exact_tails(x, n, p0)
    half = 0.5 * float(binom.pmf(x, n, p0))
    return upper - half, lower - half


def rate_exact_limit(x: float, n: float, level: float, side: str) -> float:
    """Clopper-Pearson limit at tail probability ``level``: Beta(x, n - x + 1) quantile level
    (lower), Beta(x + 1, n - x) quantile 1 - level (upper)."""
    if side == "lower":
        return 0.0 if x == 0 else float(beta.ppf(level, x, n - x + 1))
    return 1.0 if x == n else float(beta.ppf(1.0 - level, x + 1, n - x))


def rate_midp_limit(x: float, n: float, level: float, side: str) -> float:
    """The p with the mid-p tail equal to ``level``: P(X > x) + P(X = x) / 2 = level (lower),
    P(X < x) + P(X = x) / 2 = level (upper)."""
    lo, hi = 1e-300, 1.0 - 1e-16
    if side == "lower":
        if x == 0:
            return 0.0
        return brentq(lambda p: rate_midp_tails(x, n, p)[0] - level, lo, hi,
                      xtol=_XTOL, rtol=_RTOL)
    if x == n:
        return 1.0
    return brentq(lambda p: rate_midp_tails(x, n, p)[1] - level, lo, hi,
                  xtol=_XTOL, rtol=_RTOL)


# --------------------------------------------------------------------------------------- #
# Paired rates
# --------------------------------------------------------------------------------------- #


def tango_restricted_p21(b: float, c: float, n: float, lam: float) -> float:
    """Restricted MLE of the (no, yes) cell probability under lambda = lam (Tango 1998, as
    stated by Romano et al. 2013): (sqrt(B^2 - 4AC) - B) / (2A), A = 2n,
    B = -b - c + (2n - b + c) lam, C = -c lam (1 - lam)."""
    a = 2.0 * n
    bb = -b - c + (2.0 * n - b + c) * lam
    cc = -c * lam * (1.0 - lam)
    disc = max(bb * bb - 4.0 * a * cc, 0.0)
    root = math.sqrt(disc)
    # (root - bb) / (2a), written without cancellation when bb > 0.
    if bb > 0:
        return (-2.0 * cc) / (root + bb) if root + bb > 0 else 0.0
    return (root - bb) / (2.0 * a)


def tango_z(b: float, c: float, n: float, lam: float) -> float:
    """Tango's score statistic for H0: lambda = lam; 0 when b = c = 0 and lam = 0."""
    num = b - c - n * lam
    p21 = tango_restricted_p21(b, c, n, lam)
    var = n * (2.0 * p21 + lam * (1.0 - lam))
    if not var > 0:
        return 0.0 if num == 0 else math.copysign(math.inf, num)
    return num / math.sqrt(var)


def tango_z_array(b, c, n: float, lam: float) -> np.ndarray:
    """``tango_z`` elementwise over arrays of b and c (enumeration over all tables)."""
    b, c = np.broadcast_arrays(np.asarray(b, dtype=float), np.asarray(c, dtype=float))
    a = 2.0 * n
    bb = -b - c + (2.0 * n - b + c) * lam
    cc = -c * lam * (1.0 - lam)
    root = np.sqrt(np.maximum(bb * bb - 4.0 * a * cc, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        p21 = np.where(bb > 0, np.where(root + bb > 0, -2.0 * cc / (root + bb), 0.0),
                       (root - bb) / (2.0 * a))
        var = n * (2.0 * p21 + lam * (1.0 - lam))
        num = b - c - n * lam
        z = num / np.sqrt(np.where(var > 0, var, 1.0))
    edge = np.where(num == 0, 0.0, np.copysign(np.inf, num))
    return np.where(var > 0, z, edge)


def tango_limit(b: float, c: float, n: float, z: float, side: str) -> float:
    """Lower (Z(lam) = z) or upper (Z(lam) = -z) limit of Tango's interval in [-1, 1]."""
    start = (b - c) / n

    def f(lam):
        return tango_z(b, c, n, lam)

    if side == "lower":
        return _invert_outward(f, z, start, -1.0)
    return _invert_outward(f, -z, start, 1.0)


def paired_exact_tails(b: int, c: int) -> tuple:
    """(P(X >= b), P(X <= b)) for X ~ Bin(b + c, 1/2): the conditional test of lambda = 0."""
    m = b + c
    if m == 0:
        return 1.0, 1.0
    return float(binom.sf(b - 1, m, 0.5)), float(binom.cdf(b, m, 0.5))


def paired_midp_tails(b: int, c: int) -> tuple:
    """The conditional tails, each less half the probability of b."""
    m = b + c
    if m == 0:
        return 1.0, 1.0
    upper, lower = paired_exact_tails(b, c)
    half = 0.5 * float(binom.pmf(b, m, 0.5))
    return upper - half, lower - half


def two_sided(upper: float, lower: float) -> float:
    """Twice the smaller one-sided p-value, at most 1."""
    return min(1.0, 2.0 * min(upper, lower))


__all__ = [
    "paired_exact_tails",
    "paired_midp_tails",
    "rate_exact_limit",
    "rate_exact_tails",
    "rate_midp_limit",
    "rate_midp_tails",
    "rate_score_limit",
    "rate_score_z",
    "tango_limit",
    "tango_restricted_p21",
    "tango_z",
    "tango_z_array",
    "two_sided",
]
