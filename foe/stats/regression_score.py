"""
Skewness-corrected score statistic for Lin's interacted regression on a binary outcome, and the
intervals that invert it (docs/dev/derivations/lin-unequal-arms.md, section 3).

Each arm is fitted on its own in the parameters (m, b) for the regressors (1, x), with x the
covariates centred at the centring point of the regression (one or several; roadmap C3.1,
docs/dev/derivations/regression-adjustment.md, section 5.1), so m is the arm's fitted mean there.
Under H0: m1 - R m0 = theta the least-squares fit moves both arms along the first column of their
inverse cross-product matrix (closed form, section 3.1). At the restricted fit, row i has the
fitted value mu_i, clipped to [0, 1], and

    V   = N/(N - 1) [sum_1 c_i^2 q_i + R^2 sum_0 c_i^2 q_i] + P,   q_i = mu_i (1 - mu_i),
    mu3 = sum_1 c_i^3 q_i (1 - 2 mu_i) - R^3 sum_0 c_i^3 q_i (1 - 2 mu_i),

with c_i the weights that give m = sum c_i y_i, N the rows of the two arms, and
P = g' S g the variance of the covariate mean (Ye, Shao, Yi & Zhao 2023, section 3.4), g = b1 - R b0
and S = sum over all rows of (x_i - xbar)(x_i - xbar)' / N_all^2. Z is Laud's (2017) corrected score, eq. (3).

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

    x: np.ndarray  # distinct centred covariate rows, one per group (groups x p)
    y: np.ndarray  # outcome of the group, 0 or 1
    w: np.ndarray  # rows in the group
    n: float
    m: float  # fitted mean at x = 0
    b: np.ndarray  # slopes, one per covariate
    a00: float  # inverse cross-product matrix: entry (0, 0) and the rest of its first column
    a0: np.ndarray
    c: np.ndarray  # weight of each group's rows in m


def binary_arm(x, y) -> BinaryArm:
    """
    The arm's least-squares fit and the quantities of the score, from its rows: x the covariates
    centred at the regression's centring point (one column, or rows x p), y the outcome (0 or 1).

    With xa the arm's covariate means, dx = x - xa and Sxx = sum dx dx', the slopes are
    Sxx^+ sum dx (y - ya), the first column of the inverse cross-product matrix of (1, x) is
    (1/n + xa' Sxx^+ xa, -Sxx^+ xa), and c_i = 1/n - xa' Sxx^+ dx_i. Sxx^+ is the
    pseudoinverse, so a covariate that is constant within the arm (or a combination of the
    others) gets slope 0 and leaves the rest unchanged; with every covariate constant, c_i = 1/n.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float).reshape(len(y), -1)
    pairs, counts = np.unique(np.column_stack([x, y]), axis=0, return_counts=True)
    gx, gy, w = pairs[:, :-1], pairs[:, -1], counts.astype(float)
    n = float(w.sum())
    xa = (w[:, None] * gx).sum(axis=0) / n
    ya = float((w * gy).sum() / n)
    dx = gx - xa
    sxx = (dx * w[:, None]).T @ dx
    sxx_inv = _pinv(sxx)
    b = sxx_inv @ ((dx * w[:, None]).T @ (gy - ya))
    a0 = -sxx_inv @ xa
    a00 = 1.0 / n - float(xa @ a0)
    c = 1.0 / n + dx @ a0
    return BinaryArm(gx, gy, w, n, ya - float(b @ xa), b, a00, a0, c)


def _pinv(sxx: np.ndarray) -> np.ndarray:
    """Pseudoinverse of a centred cross-product matrix, scaled to unit diagonal first so that
    covariates of very different size keep their digits; a column with no spread is 0."""
    d = np.sqrt(np.diag(sxx))
    big = d.max() if d.size else 0.0
    ok = d > 1e-12 * big if big > 0 else np.zeros(d.shape, dtype=bool)
    out = np.zeros_like(sxx)
    if ok.any():
        s = d[ok]
        inner = sxx[np.ix_(ok, ok)] / np.outer(s, s)
        out[np.ix_(ok, ok)] = np.linalg.pinv(inner, rcond=1e-12, hermitian=True) / np.outer(s, s)
    return out


def _moments(arm: BinaryArm, m: float, b: np.ndarray):
    mu = np.clip(m + arm.x @ b, 0.0, 1.0)
    q = arm.w * mu * (1.0 - mu)
    return float((arm.c**2 * q).sum()), float((arm.c**3 * q * (1.0 - 2.0 * mu)).sum())


def _quadratic(g: np.ndarray, spread) -> float:
    s = np.asarray(spread, dtype=float)
    if s.ndim == 0:
        return float(s) * float(g @ g)
    return float(g @ s @ g)


def _restricted(arm1: BinaryArm, arm0: BinaryArm, theta: float, ratio: float, spread):
    r = ratio
    d = arm1.m - r * arm0.m - theta
    lam = d / (arm1.a00 + r * r * arm0.a00)
    m1, b1 = arm1.m - arm1.a00 * lam, arm1.b - arm1.a0 * lam
    m0, b0 = arm0.m + r * arm0.a00 * lam, arm0.b + r * arm0.a0 * lam
    v1, k1 = _moments(arm1, m1, b1)
    v0, k0 = _moments(arm0, m0, b0)
    big_n = arm1.n + arm0.n
    v = (v1 + r * r * v0) * big_n / (big_n - 1.0) + _quadratic(b1 - r * b0, spread)
    return d, v, k1 - r**3 * k0


def lin_score_z(arm1: BinaryArm, arm0: BinaryArm, theta: float, ratio: float = 1.0,
                spread=0.0) -> float:
    """
    Corrected score Z for H0: m1 - ratio m0 = theta. spread is S = sum (x_i - xbar)(x_i - xbar)'
    / N^2 over all rows of the regression, a p x p matrix (a number for one covariate; 0 leaves
    out the population term), entering V as g' S g with g = b1 - ratio b0. Decreasing in theta,
    and in ratio when m0 > 0.
    """
    return _scalar_score(*_restricted(arm1, arm0, theta, ratio, spread))


def lin_score_variance(arm1: BinaryArm, arm0: BinaryArm, theta: float = 0.0,
                       ratio: float = 1.0, spread=0.0) -> float:
    """The score's V for H0: m1 - ratio m0 = theta (the variance of m1 - ratio m0 at the
    restricted fit)."""
    return float(_restricted(arm1, arm0, theta, ratio, spread)[1])


def lin_score_interval_difference(arm1: BinaryArm, arm0: BinaryArm, z: float,
                                  spread=0.0) -> tuple:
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
                             spread=0.0) -> tuple:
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
    "lin_score_variance",
    "lin_score_z",
]
