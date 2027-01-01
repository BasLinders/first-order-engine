"""
Skewness-corrected score statistic for Lin's interacted regression on a binary outcome, and the
intervals that invert it (docs/dev/derivations/lin-unequal-arms.md, section 3).

Each arm is fitted on its own in the parameters (m, b) for the regressors (1, x), with x the
covariates centred at the centring point of the regression (one or several; roadmap C3.1,
docs/dev/derivations/regression-adjustment.md, section 5.1), so m is the arm's fitted mean there.
Under H0: m1 - R m0 = theta the least-squares fit moves both arms along the first column of their
inverse cross-product matrix (closed form, section 3.1). The statistic needs each arm's variance
v_a and third moment k_a of m_a at the restricted fit:

    V   = N/(N - 1) [v_1 + R^2 v_0] + P,    mu3 = k_1 - R^3 k_0,

with c_i the weights that give m = sum c_i y_i, N the rows of the two arms, and
P = g' S g the variance of the covariate mean (Ye, Shao, Yi & Zhao 2023, section 3.4), g = b1 - R b0
and S = sum over all rows of (x_i - xbar)(x_i - xbar)' / N_all^2. Z is Laud's (2017) corrected score, eq. (3).

v_a (docs/dev/derivations/regression-adjustment.md, section 5.5) is the residual variance of a linear
fit to 0/1 data. For a least-squares fit, sum mu_i (1 - mu_i) over the rows is the residual sum of
squares exactly, as long as fitted values outside [0, 1] are not clipped: clipping counts each
negative one as 0 and overstates the variance. Away from the observed rate the slopes shrink
so that the variance explained stays below M (1 - M), M the arm's restricted mean. k_a uses clipped
fitted values, as a third moment has no such identity.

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
    # inverse cross-product matrix: entry (0, 0) and the rest of its first column
    a00: float
    a0: np.ndarray
    c: np.ndarray  # weight of each group's rows in m
    mean: float  # the arm's rate
    dx: np.ndarray  # x less the arm's covariate means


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
    return BinaryArm(gx, gy, w, n, ya - float(b @ xa), b, a00, a0, c, ya, dx)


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
        out[np.ix_(ok, ok)] = np.linalg.pinv(
            inner, rcond=1e-12, hermitian=True) / np.outer(s, s)
    return out


def _moments(arm: BinaryArm, m: float, b: np.ndarray):
    """
    The variance and third moment of the arm's fitted mean, at the restricted mean ``m`` and slopes
    ``b``.

    With M the restricted mean at the arm's own covariate means and e_i = b' dx_i, the fitted values
    are u_i = M + s e_i. s is 1, or sqrt(M (1 - M) / (ya (1 - ya))) when that is smaller: then M is
    further from 1/2 than the arm's rate, and unshrunk slopes would explain more variance than an
    arm with mean M has. The variance is the larger of

        sum c_i^2 u_i (1 - u_i)    and    sum c_i^2 [M (1 - M) - s^2 mean(e_i^2)].

    The first weights each row's variance by its own c_i^2 and can fall too low, even below 0, when
    a small arm has a conversion far out in the covariates; the second is the arm's mean residual
    variance for every row.
    """
    centre = min(max(m + float((arm.x[0] - arm.dx[0]) @ b), 0.0), 1.0)
    total, own = centre * (1.0 - centre), arm.mean * (1.0 - arm.mean)
    e = arm.dx @ b
    if own > total:
        e = e * math.sqrt(total / own)
    u = centre + e
    c2 = arm.w * arm.c**2
    residual = max(total - float((arm.w * e * e).sum()) / arm.n, 0.0)
    v = max(float((c2 * u * (1.0 - u)).sum()), float(c2.sum()) * residual)
    u = np.clip(u, 0.0, 1.0)
    return v, float((arm.w * arm.c**3 * u * (1.0 - u) * (1.0 - 2.0 * u)).sum())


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
