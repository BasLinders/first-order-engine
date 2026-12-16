"""
Skewness-corrected score statistic for Lin's interacted regression on a binary outcome, and the
intervals that invert it (docs/dev/derivations/lin-unequal-arms.md, section 3).

Each arm is fitted on its own in the parameters (m, b) for the regressors (1, x), with x the
covariate centred at the centring point of the regression, so m is the arm's fitted mean there.
Under H0: m1 - R m0 = theta the least-squares fit moves both arms along the first column of their
inverse cross-product matrix (closed form, section 3.1). At the restricted fit, row i has the
fitted value mu_i, clipped to [0, 1], and

    V   = N/(N - 1) [sum_1 c_i^2 q_i + R^2 sum_0 c_i^2 q_i] + P,   q_i = mu_i (1 - mu_i),
    mu3 = sum_1 c_i^3 q_i (1 - 2 mu_i) - R^3 sum_0 c_i^3 q_i (1 - 2 mu_i),

with c_i the weights that give m = sum c_i y_i, N the rows of the two arms, and
P = (b1 - R b0)^2 s the variance of the covariate mean (Ye, Shao, Yi & Zhao 2023, section 3.4),
s = sum over all rows of (x_i - xbar)^2 / N_all^2. Z is Laud's (2017) corrected score, eq. (3).

With a constant covariate and theta = 0 (R = 1), Z equals two_sample_score_z. The restricted fit
is least squares, not the restricted maximum likelihood of Laud's Appendix A.1, so away from the
null the limits differ slightly from score_interval_difference's (decision 2 of the note).
"""

import math
from dataclasses import dataclass

import numpy as np

from foe.stats.score import LOG_RATIO_BOUND, _EDGE, _scalar_score, _solve


@dataclass(frozen=True)
class BinaryArm:
    """One arm of the interacted regression on a binary outcome, rows grouped by (x, y)."""

    x: np.ndarray  # distinct centred covariate values, one per group
    y: np.ndarray  # outcome of the group, 0 or 1
    w: np.ndarray  # rows in the group
    n: float
    m: float  # fitted mean at x = 0
    b: float  # slope
    a00: float  # inverse cross-product matrix, entries (0, 0) and (0, 1)
    a01: float
    c: np.ndarray  # weight of each group's rows in m


def binary_arm(x, y) -> BinaryArm:
    """
    The arm's least-squares fit and the quantities of the score, from its rows: x the covariate
    centred at the regression's centring point, y the outcome (0 or 1). A covariate that is
    constant within the arm gets slope 0, and then c_i = 1/n.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    pairs, counts = np.unique(np.column_stack([x, y]), axis=0, return_counts=True)
    gx, gy, w = pairs[:, 0], pairs[:, 1], counts.astype(float)
    n = float(w.sum())
    xa = float((w * gx).sum() / n)
    ya = float((w * gy).sum() / n)
    dx = gx - xa
    sxx = float((w * dx * dx).sum())
    if sxx > 0:
        b = float((w * dx * (gy - ya)).sum() / sxx)
        a00, a01 = 1.0 / n + xa * xa / sxx, -xa / sxx
        c = 1.0 / n - xa * dx / sxx
    else:
        b, a00, a01 = 0.0, 1.0 / n, 0.0
        c = np.full(gx.shape, 1.0 / n)
    return BinaryArm(gx, gy, w, n, ya - b * xa, b, a00, a01, c)


def _moments(arm: BinaryArm, m: float, b: float):
    mu = np.clip(m + b * arm.x, 0.0, 1.0)
    q = arm.w * mu * (1.0 - mu)
    return float((arm.c**2 * q).sum()), float((arm.c**3 * q * (1.0 - 2.0 * mu)).sum())


def lin_score_z(arm1: BinaryArm, arm0: BinaryArm, theta: float, ratio: float = 1.0,
                spread: float = 0.0) -> float:
    """
    Corrected score Z for H0: m1 - ratio m0 = theta. spread is s = sum (x_i - xbar)^2 / N^2 over
    all rows of the regression (0 leaves out the population term). Decreasing in theta, and in
    ratio when m0 > 0.
    """
    r = ratio
    d = arm1.m - r * arm0.m - theta
    lam = d / (arm1.a00 + r * r * arm0.a00)
    m1, b1 = arm1.m - arm1.a00 * lam, arm1.b - arm1.a01 * lam
    m0, b0 = arm0.m + r * arm0.a00 * lam, arm0.b + r * arm0.a01 * lam
    v1, k1 = _moments(arm1, m1, b1)
    v0, k0 = _moments(arm0, m0, b0)
    big_n = arm1.n + arm0.n
    v = (v1 + r * r * v0) * big_n / (big_n - 1.0) + (b1 - r * b0) ** 2 * spread
    return _scalar_score(d, v, k1 - r**3 * k0)


def lin_score_interval_difference(arm1: BinaryArm, arm0: BinaryArm, z: float,
                                  spread: float = 0.0) -> tuple:
    """
    Limits (lower, upper) for m1 - m0 that solve Z(theta) = z and Z(theta) = -z; z is the
    critical value (1 - alpha/2 two-sided, 1 - alpha for one bound). A limit that is not crossed
    is the end of the range, -1 or 1 (widened to the estimate if that lies outside).
    """
    def f(t):
        return lin_score_z(arm1, arm0, t, 1.0, spread)

    est = arm1.m - arm0.m
    lo_end, hi_end = min(-1.0, est), max(1.0, est)
    lo, hi = lo_end + _EDGE, hi_end - _EDGE
    low, high = _solve(f, z, lo, hi), _solve(f, -z, lo, hi)
    return (lo_end if low == lo else low), (hi_end if high == hi else high)


def lin_score_interval_ratio(arm1: BinaryArm, arm0: BinaryArm, z: float,
                             spread: float = 0.0) -> tuple:
    """
    Limits (lower, upper) for m1 / m0, searched on log(ratio); needs m0 > 0. A lower limit that
    is not crossed is 0, an upper one inf.
    """
    def f(t):
        return lin_score_z(arm1, arm0, 0.0, math.exp(t), spread)

    lo, hi = -LOG_RATIO_BOUND, LOG_RATIO_BOUND
    t = _solve(f, z, lo, hi)
    low = 0.0 if t == lo else (math.inf if t == hi else math.exp(t))
    t = _solve(f, -z, lo, hi)
    high = math.inf if t == hi else (0.0 if t == lo else math.exp(t))
    return low, high


__all__ = [
    "BinaryArm",
    "binary_arm",
    "lin_score_interval_difference",
    "lin_score_interval_ratio",
    "lin_score_z",
]
