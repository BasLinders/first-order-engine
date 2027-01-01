"""
Skewness-corrected score statistics for binomial rates (roadmap item C1.9).

Laud (2017), *Equal-tailed confidence intervals for comparison of rates*, Pharmaceutical
Statistics 16(5):334-348, following Gart & Nam (1990). With a contrast S, its variance V and
third central moment mu3 at the null value, the corrected score Z solves eq. (3),

    Z = S / sqrt(V) - (Z**2 - 1) * mu3 / (6 * V**1.5),

which Appendix A.5 writes as the quadratic A Z**2 + B Z + C = 0 with A = mu3 / (6 V),
B = sqrt(V), C = -(S + A). The root used, Z = -2C / (B + sqrt(B**2 - 4AC)), equals Laud's
(-B + sqrt(B**2 - 4AC)) / (2A) and stays exact as A -> 0, where Z = S / sqrt(V).

The score intervals for the rate difference and the rate ratio (roadmap item C1.10) invert the
same statistic: Laud (2017), Appendix A.1 and A.2, with the restricted maximum-likelihood
estimates of Miettinen & Nurminen (1985) that Laud reproduces.

Derivation and evidence: docs/dev/derivations/two-proportion-skewness.md (the test) and
docs/dev/derivations/fixed-horizon-score.md (the intervals and the reduction factor).
"""

import math

import numpy as np
from scipy.optimize import brentq


def corrected_score(s, v, mu3) -> np.ndarray:
    """
    The skewness-corrected score Z of Laud (2017), eq. (3), elementwise.

    Edge cases: V <= 0 (no variance) gives 0. When the quadratic has no real root
    (B**2 - 4AC < 0, a large score against the direction of the skew), Z is the vertex
    -B / (2A), where the two sides of eq. (3) come closest.
    """
    s, v, mu3 = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (s, v, mu3)))
    ok = v > 0
    v_safe = np.where(ok, v, 1.0)
    a = np.where(ok, mu3, 0.0) / (6.0 * v_safe)
    b = np.sqrt(v_safe)
    c = -(np.where(ok, s, 0.0) + a)
    disc = b * b - 4.0 * a * c
    real = disc >= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        root = -2.0 * c / (b + np.sqrt(np.where(real, disc, 0.0)))
        vertex = -b / (2.0 * a)
    z = np.where(real, root, vertex)
    return np.where(ok & np.isfinite(z), z, 0.0)


def two_sample_score_z(x1, n1, x2, n2, phi: float = 1.0) -> np.ndarray:
    """
    Corrected score Z for H0: p1 = p2 (rate 1 minus rate 2), elementwise.

    Laud (2017), Appendix A.1 (rate difference) at theta = 0, where the restricted estimates
    are the pooled rate p = (x1 + x2) / N, N = n1 + n2:

        S = x1/n1 - x2/n2,  V = p(1 - p)(1/n1 + 1/n2) N/(N - 1),
        mu3 = p(1 - p)(1 - 2p)(1/n1**2 - 1/n2**2).

    mu3 is 0 for equal arms, so Z is then the pooled z times sqrt((N - 1)/N). An empty arm
    (n1 or n2 = 0) gives 0.

    phi, a variance reduction factor, scales V by phi and mu3 by phi**1.5, keeping the
    standardized skewness mu3 / V**1.5 (FOE's choice; Laud has no such factor).
    """
    x1, n1, x2, n2 = (np.asarray(a, dtype=float) for a in (x1, n1, x2, n2))
    ok = (n1 > 0) & (n2 > 0)
    n1s, n2s = np.where(ok, n1, 1.0), np.where(ok, n2, 1.0)
    big_n = n1s + n2s
    p = (x1 + x2) / big_n
    s = x1 / n1s - x2 / n2s
    v = p * (1.0 - p) * (1.0 / n1s + 1.0 / n2s) * big_n / (big_n - 1.0)
    mu3 = p * (1.0 - p) * (1.0 - 2.0 * p) * (1.0 / n1s**2 - 1.0 / n2s**2)
    v, mu3 = v * phi, mu3 * phi**1.5
    return np.where(ok, corrected_score(s, np.where(ok, v, 0.0), mu3), 0.0)


def one_sample_score_z(x, n, p0: float) -> np.ndarray:
    """
    Corrected score Z for H0: p = p0, elementwise.

    Laud (2017), Appendix A.4 (single binomial rate): S = x/n - p0, V = p0(1 - p0)/n,
    mu3 = p0(1 - p0)(1 - 2p0)/n**2. n = 0, or p0 at 0 or 1, gives 0.
    """
    x, n = np.asarray(x, dtype=float), np.asarray(n, dtype=float)
    ok = n > 0
    ns = np.where(ok, n, 1.0)
    q = p0 * (1.0 - p0)
    v = np.where(ok, q / ns, 0.0)
    mu3 = q * (1.0 - 2.0 * p0) / ns**2
    return corrected_score(x / ns - p0, v, mu3)


# Interval ends: the difference is searched on (-1, 1) and the ratio on log(theta) in
# (-LOG_RATIO_BOUND, LOG_RATIO_BOUND); a limit that does not cross inside is the end itself
# (-1 or 1; 0 or inf for the ratio).
_EDGE = 1e-12
LOG_RATIO_BOUND = 40.0


def _scalar_score(s: float, v: float, mu3: float) -> float:
    """corrected_score for one value, without array overhead."""
    if not v > 0:
        return 0.0
    a = mu3 / (6.0 * v)
    b = math.sqrt(v)
    c = -(s + a)
    disc = b * b - 4.0 * a * c
    z = -2.0 * c / (b + math.sqrt(disc)) if disc >= 0 else -b / (2.0 * a)
    return z if math.isfinite(z) else 0.0


def _difference_restricted(x1, n1, x2, n2, theta):
    """Restricted MLEs (p1, p2) under p1 - p2 = theta: Laud (2017), Appendix A.1, the cubic's
    closed form, with the arccos input clipped to [-1, 1]."""
    big_n, x = n1 + n2, x1 + x2
    a = big_n
    b = (n1 + 2.0 * n2) * theta - big_n - x
    c = (n2 * theta - big_n - 2.0 * x2) * theta + x
    d = x2 * theta * (1.0 - theta)
    v = b**3 / (3.0 * a) ** 3 - b * c / (6.0 * a * a) + d / (2.0 * a)
    u = math.copysign(math.sqrt(max(b * b / (3.0 * a) ** 2 - c / (3.0 * a), 0.0)), v)
    if u == 0.0:
        p2 = -b / (3.0 * a)
    else:
        w = (math.pi + math.acos(min(max(v / u**3, -1.0), 1.0))) / 3.0
        p2 = 2.0 * u * math.cos(w) - b / (3.0 * a)
    p2 = _polish_cubic(a, b, c, d, p2, max(0.0, -theta), min(1.0, 1.0 - theta))
    p2 = min(max(p2, 0.0), 1.0)
    return min(max(p2 + theta, 0.0), 1.0), p2


def _polish_cubic(a, b, c, d, p, lo, hi, steps: int = 3):
    """
    Newton steps on a p**3 + b p**2 + c p + d = 0 from the closed-form root ``p``: the same
    root, to the precision of the cubic's own terms. The closed form takes p as a difference
    of numbers near b / (3a), so with very unequal arms its absolute error (about 1e-13 at
    1 : 1e6 visitors) can exceed a rate near 0, where the skewness term of a one-visitor arm
    magnifies it (roadmap C1.4, property-tests.md). A step that leaves [lo, hi] is not taken.
    """
    for _ in range(steps):
        f = ((a * p + b) * p + c) * p + d
        slope = (3.0 * a * p + 2.0 * b) * p + c
        if f == 0.0 or slope == 0.0 or not math.isfinite(slope):
            break
        q = p - f / slope
        if not lo <= q <= hi:
            break
        p = q
    return p


def _ratio_restricted(x1, n1, x2, n2, theta):
    """Restricted MLEs (p1, p2) under p1 = p2 * theta: Laud (2017), Appendix A.2.

    Laud's root [-B - sqrt(B**2 - 4AC)] / (2A) is computed as 2C / (-B + sqrt(B**2 - 4AC)), the
    same number without cancellation as theta -> 0; at theta = 0 it is Laud's X / (x1 + n2).
    """
    big_n, x = n1 + n2, x1 + x2
    a = big_n * theta
    b = -(n1 * theta + x1 + n2 + x2 * theta)
    p2 = 2.0 * x / (-b + math.sqrt(max(b * b - 4.0 * a * x, 0.0)))
    p2 = min(max(p2, 0.0), 1.0)
    return min(max(p2 * theta, 0.0), 1.0), p2


def _third(p: float, n: float) -> float:
    return p * (1.0 - p) * (1.0 - 2.0 * p) / (n * n)


def score_z_difference(x1, n1, x2, n2, theta: float, phi: float = 1.0) -> float:
    """
    Corrected score Z(theta) for H0: p1 - p2 = theta, Laud (2017) eq. (3) with Appendix A.1:
    S = x1/n1 - x2/n2 - theta, V = [p1(1-p1)/n1 + p2(1-p2)/n2] N/(N-1),
    mu3 = p1(1-p1)(1-2p1)/n1**2 - p2(1-p2)(1-2p2)/n2**2 at the restricted MLEs.
    Decreasing in theta; at theta = 0 it equals two_sample_score_z.

    The cubic is solved for the smaller arm's rate, through Z(x1, n1, x2, n2, theta) =
    -Z(x2, n2, x1, n1, -theta): the other rate follows by adding theta, which keeps its digits
    in the larger arm, whose term in V is the smaller.
    """
    if n1 < n2:
        return -score_z_difference(x2, n2, x1, n1, -theta, phi)
    x1, n1, x2, n2 = float(x1), float(n1), float(x2), float(n2)
    p1, p2 = _difference_restricted(x1, n1, x2, n2, theta)
    big_n = n1 + n2
    v = (p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2) * big_n / (big_n - 1.0)
    mu3 = _third(p1, n1) - _third(p2, n2)
    return _scalar_score(x1 / n1 - x2 / n2 - theta, v * phi, mu3 * phi**1.5)


def score_z_ratio(x1, n1, x2, n2, theta: float, phi: float = 1.0) -> float:
    """
    Corrected score Z(theta) for H0: p1 / p2 = theta, Laud (2017) eq. (3) with Appendix A.2:
    S = x1/n1 - theta x2/n2, V = [p1(1-p1)/n1 + theta**2 p2(1-p2)/n2] N/(N-1),
    mu3 = p1(1-p1)(1-2p1)/n1**2 - theta**3 p2(1-p2)(1-2p2)/n2**2 at the restricted MLEs.
    Decreasing in theta; at theta = 1 it equals two_sample_score_z.
    """
    x1, n1, x2, n2 = float(x1), float(n1), float(x2), float(n2)
    p1, p2 = _ratio_restricted(x1, n1, x2, n2, theta)
    big_n = n1 + n2
    v = (p1 * (1.0 - p1) / n1 + theta * theta * \
         p2 * (1.0 - p2) / n2) * big_n / (big_n - 1.0)
    mu3 = _third(p1, n1) - theta**3 * _third(p2, n2)
    return _scalar_score(x1 / n1 - theta * x2 / n2, v * phi, mu3 * phi**1.5)


def _solve(f, target: float, lo: float, hi: float) -> float:
    """The t in [lo, hi] with f(t) = target for decreasing f; an end when it is not crossed."""
    f_lo, f_hi = f(lo) - target, f(hi) - target
    if f_lo <= 0.0:
        return lo
    if f_hi >= 0.0:
        return hi
    return brentq(lambda t: f(t) - target, lo, hi, xtol=1e-14, rtol=4 * np.finfo(float).eps)


def score_interval_difference(x1, n1, x2, n2, z: float, phi: float = 1.0) -> tuple:
    """
    Limits (lower, upper) for p1 - p2 that solve Z(theta) = z and Z(theta) = -z (Laud 2017,
    Appendix A.1). z is the critical value: the 1 - alpha/2 normal quantile for a two-sided
    interval, 1 - alpha for one bound. The interval excludes 0 exactly when |Z(0)| > z.
    Limits stay within [-1, 1]. Needs n1, n2 > 0.
    """
    if x1 + x2 > (n1 - x1) + (n2 - x2):    # rates near 1: p(1 - p) keeps more digits as q p
        low, high = score_interval_difference(n1 - x1, n1, n2 - x2, n2, z, phi)
        return -high, -low

    def f(t):
        return score_z_difference(x1, n1, x2, n2, t, phi)

    d = x1 / n1 - x2 / n2
    return _solve_outward(f, z, d, -1.0), _solve_outward(f, -z, d, 1.0)


def _solve_outward(f, target: float, start: float, end: float) -> float:
    """
    The t between start and end with f(t) = target for decreasing f, searched outward from
    start (the observed difference, where S = 0) at end + (start - end) 10**-k, k = 1, 2, ...
    Near theta = -1 or 1 a restricted MLE sits within 1e-12 of 0 or 1 and Z loses its digits,
    so the search reaches the end only when no closer point crosses the target. As theta goes
    to an end, V goes to 0 while S keeps its sign, so Z is unbounded and a limit equals the end
    only when S is 0 there: x1 = 0, x2 = n2 at -1, or x1 = n1, x2 = 0 at 1.
    """
    g_in = f(start) - target
    if g_in == 0.0:
        return start
    if (g_in > 0.0) == (end < start):    # the root lies on the far side of start
        lo, hi = -1.0 + _EDGE, 1.0 - _EDGE
        t = _solve(f, target, lo, hi)
        return -1.0 if t == lo else (1.0 if t == hi else t)
    inner = start
    for k in range(1, 13):
        t = end + (start - end) * 10.0**-k
        if t == end:
            break
        g = f(t) - target
        if g == 0.0:
            return t
        if (g > 0.0) != (g_in > 0.0):
            a, b = min(t, inner), max(t, inner)
            return brentq(lambda u: f(u) - target, a, b, xtol=1e-14, rtol=4 * np.finfo(float).eps)
        inner = t
    return end


def score_interval_ratio(x1, n1, x2, n2, z: float, phi: float = 1.0) -> tuple:
    """
    Limits (lower, upper) for p1 / p2 that solve Z(theta) = z and Z(theta) = -z (Laud 2017,
    Appendix A.2), searched on log(theta). The lower limit is 0 when x1 = 0 and the upper is
    inf when x2 = 0. The interval excludes 1 exactly when |Z(1)| > z. Needs n1, n2 > 0.
    """
    def f(t):
        return score_z_ratio(x1, n1, x2, n2, math.exp(t), phi)

    lo, hi = -LOG_RATIO_BOUND, LOG_RATIO_BOUND
    low, high = 0.0, math.inf
    if x1 != 0:
        t = _solve(f, z, lo, hi)
        low = 0.0 if t == lo else (math.inf if t == hi else math.exp(t))
    if x2 != 0:
        t = _solve(f, -z, lo, hi)
        high = math.inf if t == hi else (0.0 if t == lo else math.exp(t))
    return low, high


def difference_restricted_rates(x1, n1, x2, n2, theta):
    """
    Restricted maximum-likelihood rates (p1, p2) under p1 - p2 = theta, elementwise: the same
    cubic as ``score_z_difference`` (Laud 2017, Appendix A.1; Miettinen & Nurminen 1985),
    solved for the smaller arm's rate and polished by Newton steps. Needs n1, n2 > 0.
    """
    x1, n1, x2, n2, theta = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (x1, n1, x2, n2, theta))
    )
    swap = n1 < n2
    # Solve with arm 1 the larger: (x1, n1, x2, n2, theta) -> (x2, n2, x1, n1, -theta).
    a1, m1 = np.where(swap, x2, x1), np.where(swap, n2, n1)
    a2, m2 = np.where(swap, x1, x2), np.where(swap, n1, n2)
    th = np.where(swap, -theta, theta)
    big_n, x = m1 + m2, a1 + a2
    a = big_n
    b = (m1 + 2.0 * m2) * th - big_n - x
    c = (m2 * th - big_n - 2.0 * a2) * th + x
    d = a2 * th * (1.0 - th)
    v = b**3 / (3.0 * a) ** 3 - b * c / (6.0 * a * a) + d / (2.0 * a)
    u = np.copysign(np.sqrt(np.maximum(b * b / (3.0 * a) ** 2 - c / (3.0 * a), 0.0)), v)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (np.pi + np.arccos(np.clip(v / u**3, -1.0, 1.0))) / 3.0
    p2 = np.where(u == 0.0, -b / (3.0 * a), 2.0 * u * np.cos(w) - b / (3.0 * a))
    lo, hi = np.maximum(0.0, -th), np.minimum(1.0, 1.0 - th)
    for _ in range(3):
        f = ((a * p2 + b) * p2 + c) * p2 + d
        slope = (3.0 * a * p2 + 2.0 * b) * p2 + c
        with np.errstate(divide="ignore", invalid="ignore"):
            q = p2 - f / slope
        ok = (f != 0.0) & (slope != 0.0) & np.isfinite(q) & (q >= lo) & (q <= hi)
        p2 = np.where(ok, q, p2)
    p2 = np.clip(p2, 0.0, 1.0)
    p1 = np.clip(p2 + th, 0.0, 1.0)
    return np.where(swap, p2, p1), np.where(swap, p1, p2)


def score_z_difference_array(x1, n1, x2, n2, theta, phi: float = 1.0) -> np.ndarray:
    """
    ``score_z_difference`` elementwise over arrays of counts and theta: the corrected score
    Z(theta) for H0: p1 - p2 = theta at the restricted rates. Needs n1, n2 > 0.
    """
    x1, n1, x2, n2, theta = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (x1, n1, x2, n2, theta))
    )
    p1, p2 = difference_restricted_rates(x1, n1, x2, n2, theta)
    big_n = n1 + n2
    v = (p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2) * big_n / (big_n - 1.0)
    mu3 = p1 * (1 - p1) * (1 - 2 * p1) / n1**2 - p2 * (1 - p2) * (1 - 2 * p2) / n2**2
    return corrected_score(x1 / n1 - x2 / n2 - theta, v * phi, mu3 * phi**1.5)


__all__ = [
    "corrected_score",
    "difference_restricted_rates",
    "one_sample_score_z",
    "score_interval_difference",
    "score_interval_ratio",
    "score_z_difference",
    "score_z_difference_array",
    "score_z_ratio",
    "two_sample_score_z",
]
