"""
Exact unconditional score intervals for two binomial rates (roadmap item C1.10, second step).

The tail method of Chan & Zhang (1999), as given by Agresti & Min (2001), eq. (1) and §5-6, and
by Hawila & Berg (2021), arXiv:2104.04660, eq. (2)-(4) and §2.3. Arm 1 is the challenger
(x1 of n1), arm 2 the control (x2 of n2); theta is p1 - p2 ("difference") or p1 / p2 ("ratio").

For a hypothesised theta every table (x1, x2) is ordered by the Miettinen-Nurminen score
T = S / sqrt(V~) without skewness correction (Laud 2017, Appendix A.1 and A.2 for S, V~ and the
restricted estimates). The two exact one-sided p-values of the observed table are

    P_U(theta) = sup_q Pr[T >= t_obs],   P_L(theta) = sup_q Pr[T <= t_obs],

over the nuisance rate q = p2 on the line where the parameter equals theta (closed range). The
two-sided interval holds the theta with P_U > alpha/2 and P_L > alpha/2; a one-sided bound uses
one tail at alpha. Each limit is the outermost theta where its tail exceeds the level (the hull
of the accepted set, Agresti & Min §5).

Known limitation: the accepted set can have islands beyond the first crossing, some only
0.3-0.6% of the score interval's half-width wide. The search scans a window beyond each
crossing at a step of SPACING (0.5%) of that distance, so an island narrower than the step can
be missed and the interval is then slightly short of the hull. Each tail's miss rate is
therefore at most alpha/2 up to such islands: the worst measured, over all rates at 50 : 12
and 20 : 80 visitors, was 2.52% against 2.5% (2.60% at a 2% step, 2.60% with no scan).

Possible future work: an exact island search. For a fixed region the tail is monotone in theta
(it falls outward), so islands can only start where the region changes. The scan already uses
this to skip points (a region contained in an evaluated rejected one is rejected too), which
removes almost all work for the difference but little for the ratio at larger arms, where the
region's boundary rotates rather than shrinks. Finding every island exactly would remove the
limitation above; open-ended research, left for later
(docs/dev/derivations/boschloo-intervals.md, decision 4).

The score rises with x1 and falls with x2 (Barnard's conditions), so {T >= t} is a staircase:
for each x1 the x2 from 0 up to a cut. The tail at q is then a sum over x1 of a binomial
probability times a binomial CDF, found by a binary search per x1. tests/test_exact_unconditional.py
checks the staircase against all tables.

Derivation, evidence and decisions: docs/dev/derivations/boschloo-intervals.md.
"""

import math
from typing import Callable, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, xlog1py, xlogy

DIFFERENCE = "difference"
RATIO = "ratio"

# Supremum over the nuisance rate: a closed grid, then a bounded search over the two grid
# intervals around every grid maximum above PEAK_SHARE of the best (decision 3).
GRID_POINTS = 100
PEAK_SHARE = 0.1
PEAK_XTOL = 1e-4  # of a grid step

# Tables whose score is within TIE_TOL (relative) of the observed one count as ties, on the
# observed table's side of both tails.
TIE_TOL = 1e-10

# Limit search (decision 4), on theta for the difference and on log(theta) for the ratio.
# Scan unit: about the score interval's distance from the estimate to the limit (see interval).
# The window beyond a crossing is WINDOW units (islands reached at most 0.76 unit in the
# measurement), scanned at SPACING units; islands narrower than SPACING can be missed.
WINDOW = 1.0
SPACING = 0.005
BISECT_XTOL = 1e-7
RECENT_REJECTED = 20  # rejected regions kept for skipping scan points
LOG_RATIO_BOUND = 40.0
_EDGE = 1e-9


# --------------------------------------------------------------------------- #
#  Score
# --------------------------------------------------------------------------- #


def restricted_difference(x1, n1, x2, n2, theta):
    """Restricted MLEs (p1, p2) under p1 - p2 = theta, elementwise: Laud (2017), Appendix A.1,
    the cubic's closed form (Miettinen & Nurminen 1985), arccos input clipped to [-1, 1]."""
    x1, x2 = np.asarray(x1, dtype=float), np.asarray(x2, dtype=float)
    big_n, x = n1 + n2, x1 + x2
    a = float(big_n)
    b = (n1 + 2.0 * n2) * theta - big_n - x
    c = (n2 * theta - big_n - 2.0 * x2) * theta + x
    d = x2 * theta * (1.0 - theta)
    v = b**3 / (3.0 * a) ** 3 - b * c / (6.0 * a * a) + d / (2.0 * a)
    u = np.copysign(np.sqrt(np.maximum(b * b / (3.0 * a) ** 2 - c / (3.0 * a), 0.0)), v)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (np.pi + np.arccos(np.clip(v / u**3, -1.0, 1.0))) / 3.0
        p2 = np.where(u == 0.0, -b / (3.0 * a), 2.0 * u * np.cos(w) - b / (3.0 * a))
    p2 = np.clip(p2, 0.0, 1.0)
    return np.clip(p2 + theta, 0.0, 1.0), p2


def restricted_ratio(x1, n1, x2, n2, theta):
    """Restricted MLEs (p1, p2) under p1 = theta * p2, elementwise: Laud (2017), Appendix A.2,
    root written as 2C / (-B + sqrt(B**2 - 4AC)) (no cancellation as theta -> 0)."""
    x1, x2 = np.asarray(x1, dtype=float), np.asarray(x2, dtype=float)
    big_n, x = n1 + n2, x1 + x2
    a = big_n * theta
    b = -(n1 * theta + x1 + n2 + x2 * theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        p2 = 2.0 * x / (-b + np.sqrt(np.maximum(b * b - 4.0 * a * x, 0.0)))
    p2 = np.clip(np.nan_to_num(p2), 0.0, 1.0)
    return np.clip(p2 * theta, 0.0, 1.0), p2


def score(x1, n1, x2, n2, theta: float, kind: str) -> np.ndarray:
    """
    Miettinen-Nurminen score T(theta) = S / sqrt(V~), elementwise over tables, without skewness
    correction and without the N/(N - 1) factor (it scales every table alike). Difference:
    S = x1/n1 - x2/n2 - theta, V~ = p1(1-p1)/n1 + p2(1-p2)/n2; ratio: S = x1/n1 - theta x2/n2,
    V~ = p1(1-p1)/n1 + theta**2 p2(1-p2)/n2, at the restricted estimates. V~ = 0 gives T = 0.
    """
    x1, x2 = np.asarray(x1, dtype=float), np.asarray(x2, dtype=float)
    if kind == DIFFERENCE:
        p1, p2 = restricted_difference(x1, n1, x2, n2, theta)
        s = x1 / n1 - x2 / n2 - theta
        v = p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2
    else:
        p1, p2 = restricted_ratio(x1, n1, x2, n2, theta)
        s = x1 / n1 - theta * x2 / n2
        v = p1 * (1.0 - p1) / n1 + theta * theta * p2 * (1.0 - p2) / n2
    s, v = np.broadcast_arrays(s, v)
    return np.divide(s, np.sqrt(v), out=np.zeros(v.shape), where=v > 0)


def region_cut(n1: int, n2: int, theta: float, kind: str, t_obs: float, upper: bool):
    """
    For each x1 = 0..n1, the cut c(x1) such that the tail region is x2 < c(x1) (upper tail,
    T >= t_obs) or x2 >= c(x1) (lower tail, T <= t_obs). Ties within TIE_TOL count as in the
    region. A binary search per x1, valid because T falls with x2.
    """
    tol = TIE_TOL * max(1.0, abs(t_obs))
    x1 = np.arange(n1 + 1, dtype=float)
    lo = np.zeros(n1 + 1, dtype=np.int64)  # pred true below lo
    hi = np.full(n1 + 1, n2 + 1, dtype=np.int64)  # pred false at and above hi
    while True:
        open_ = lo < hi
        if not open_.any():
            break
        mid = (lo + hi) // 2
        t = score(x1, n1, np.minimum(mid, n2), n2, theta, kind)
        # upper: pred(x2) = T >= t_obs - tol, true on a prefix of x2.
        # lower: pred(x2) = T > t_obs + tol (not in region), true on a prefix of x2.
        pred = (t >= t_obs - tol) if upper else (t > t_obs + tol)
        pred &= open_
        lo = np.where(pred, mid + 1, lo)
        hi = np.where(open_ & ~pred, mid, hi)
    return lo


# --------------------------------------------------------------------------- #
#  Tail probability and its supremum over the nuisance rate
# --------------------------------------------------------------------------- #


def _log_choose(n: int) -> np.ndarray:
    k = np.arange(n + 1, dtype=float)
    return gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)


def _pmf_rows(log_choose: np.ndarray, p: np.ndarray, k0: int = 0, n: int = -1) -> np.ndarray:
    """Binomial probabilities of counts k0 .. k0 + len(log_choose) - 1 out of n (default: all
    counts, n = len(log_choose) - 1), one row per rate in p."""
    if n < 0:
        n = log_choose.size - 1
    k = np.arange(k0, k0 + log_choose.size, dtype=float)
    p = np.clip(p, 0.0, 1.0)[:, None]
    return np.exp(log_choose + xlogy(k, p) + xlog1py(n - k, -p))


def nuisance_range(theta: float, kind: str) -> Tuple[float, float]:
    """Closed range of q = p2 on the line where the parameter equals theta."""
    if kind == DIFFERENCE:
        return max(0.0, -theta), min(1.0, 1.0 - theta)
    return 0.0, min(1.0, 1.0 / theta)


def _window(n: int, p_lo: float, p_hi: float) -> Tuple[int, int]:
    """Counts k outside [k_lo, k_hi) have probability below e**-45 for every rate in
    [p_lo, p_hi]: Bernstein's inequality with t = 10 sd + 30 beyond the mean."""
    sd = math.sqrt(n * max(p_hi * (1.0 - p_lo), 0.0))
    reach = 10.0 * sd + 30.0
    return max(0, int(n * p_lo - reach)), min(n + 1, int(math.ceil(n * p_hi + reach)) + 1)


def _tail_function(n1, n2, theta, kind, cut, upper) -> Callable:
    """q -> Pr_{theta,q}[table in the region given by cut], for an array of q (all counts) or,
    through .scalar(q, q_lo, q_hi), for one q in [q_lo, q_hi] (counts truncated by _window)."""
    lc1, lc2 = _log_choose(n1), _log_choose(n2)

    def rates(q):
        p1 = q + theta if kind == DIFFERENCE else q * theta
        return np.clip(p1, 0.0, 1.0), np.clip(q, 0.0, 1.0)

    def combine(b1, b2, cut1):
        zeros = np.zeros((b2.shape[0], 1))
        if upper:  # Pr[X2 < c] from the left
            f2 = np.concatenate([zeros, np.cumsum(b2, axis=1)], axis=1)
        else:  # Pr[X2 >= c] from the right
            f2 = np.concatenate(
                [np.cumsum(b2[:, ::-1], axis=1)[:, ::-1], zeros], axis=1)
        return np.minimum((b1 * f2[:, cut1]).sum(axis=1), 1.0)

    def mass(q):
        q = np.atleast_1d(np.asarray(q, dtype=float))
        p1, p2 = rates(q)
        return combine(_pmf_rows(lc1, p1), _pmf_rows(lc2, p2), cut)

    def scalar(q, q_lo, q_hi):
        (p1, p2), (r1, r2), (s1, s2) = rates(np.array([q])), *(
            rates(np.array([v])) for v in (q_lo, q_hi)
        )
        a1, e1 = _window(n1, min(r1[0], s1[0]), max(r1[0], s1[0]))
        a2, e2 = _window(n2, r2[0], s2[0])
        b1 = _pmf_rows(lc1[a1:e1], p1, a1, n1)
        b2 = _pmf_rows(lc2[a2:e2], p2, a2, n2)
        # cut in window coordinates: below the window -> 0 counts, above -> all of it
        c = np.clip(cut[a1:e1] - a2, 0, e2 - a2)
        return float(combine(b1, b2, c)[0])

    mass.scalar = scalar
    return mass


def supremum(mass: Callable, lo: float, hi: float, stop_above: float = 2.0) -> float:
    """
    sup of mass over [lo, hi]: a GRID_POINTS grid over the closed range, then a bounded scalar
    search over the two grid intervals around every grid local maximum above PEAK_SHARE of the
    best grid value. Returns as soon as a value above stop_above is found (enough to decide
    whether a tail exceeds a level).
    """
    if hi <= lo:
        return float(mass(lo)[0])
    g = np.linspace(lo, hi, GRID_POINTS)
    m = mass(g)
    best = float(m.max())
    if best <= 0.0 or best > stop_above:
        return min(max(best, 0.0), 1.0)
    step = g[1] - g[0]
    left = np.concatenate([[-np.inf], m[:-1]])
    right = np.concatenate([m[1:], [-np.inf]])
    peaks = np.flatnonzero((m >= left) & (m >= right) & (m > PEAK_SHARE * best))
    for i in peaks[np.argsort(-m[peaks])]:
        a, b = max(lo, g[i] - step), min(hi, g[i] + step)
        r = minimize_scalar(
            lambda t: -mass.scalar(t, a, b),
            bounds=(a, b),
            method="bounded",
            options={"xatol": step * PEAK_XTOL},
        )
        best = max(best, -float(r.fun))
        if best > stop_above:
            break
    return min(best, 1.0)


def tail(
    x1: int, n1: int, x2: int, n2: int, theta: float, kind: str, upper: bool,
    stop_above: float = 2.0,
) -> float:
    """Exact unconditional p-value P_U(theta) (upper=True) or P_L(theta) of table (x1, x2).
    With stop_above, any value above it may be returned once one is found."""
    return _tail_of_region(n1, n2, theta, kind, _cut(x1, n1, x2, n2, theta, kind, upper),
                           upper, stop_above)


def _cut(x1, n1, x2, n2, theta, kind, upper):
    t_obs = float(score(x1, n1, x2, n2, theta, kind))
    return region_cut(n1, n2, theta, kind, t_obs, upper)


def _tail_of_region(n1, n2, theta, kind, cut, upper, stop_above=2.0) -> float:
    lo, hi = nuisance_range(theta, kind)
    return supremum(_tail_function(n1, n2, theta, kind, cut, upper), lo, hi, stop_above)


def _contained(cut, other, upper: bool) -> bool:
    """Is the region given by cut contained in the one given by other?"""
    return bool((cut <= other).all() if upper else (cut >= other).all())


# --------------------------------------------------------------------------- #
#  Limits
# --------------------------------------------------------------------------- #


def _to_theta(u: float, kind: str) -> float:
    return u if kind == DIFFERENCE else math.exp(u)


def limit(
    x1: int,
    n1: int,
    x2: int,
    n2: int,
    kind: str,
    lower: bool,
    level: float,
    start: float,
    window: float,
    spacing: float,
) -> float:
    """
    One limit: the outermost theta whose tail exceeds level (lower limit: P_U; upper: P_L).

    Searched on u = theta (difference) or log(theta) (ratio). From start (a guess on the u
    scale, e.g. the score interval's limit), fixed steps of `window` find a bracket around a
    crossing, bisected to BISECT_XTOL; then the points of `window` beyond it, `spacing` apart,
    are scanned, and if any is accepted the crossing beyond the outermost one is bisected and
    scanned again (decision 4). No doubling steps: they can jump over an accepted island.
    Islands narrower than `spacing` can be missed (see the module docstring).

    The scan runs outward and skips the tail of a point whose region is contained in that of a
    rejected point further in: for a fixed region the tail only falls as theta moves outward
    (docs/dev/derivations/boschloo-intervals.md, §3.4), and a smaller region has less
    probability, so such a point is rejected too. This changes the work, not the result.
    Returns the limit on the theta scale; the range end (-1 / 1, 0 / inf) when it is accepted.
    """
    sign = -1.0 if lower else 1.0  # outward direction on u
    if kind == DIFFERENCE:
        edge = sign * (1.0 - _EDGE)
        est = x1 / n1 - x2 / n2
    else:
        edge = sign * LOG_RATIO_BOUND
        est = math.log(max(x1 / n1, 1e-300) / max(x2 / n2, 1e-300))
        est = min(max(est, -LOG_RATIO_BOUND), LOG_RATIO_BOUND)

    def accepted(u: float) -> bool:
        return tail(x1, n1, x2, n2, _to_theta(u, kind), kind, lower, stop_above=level) > level

    def beyond(a: float, b: float) -> bool:  # is a at or beyond b in the outward direction
        return sign * (a - b) >= 0.0

    edge_value = (-1.0 if kind == DIFFERENCE else 0.0) if lower else (
        1.0 if kind == DIFFERENCE else math.inf
    )
    if accepted(edge):
        return edge_value

    # Bracket: inner (accepted) and outer (rejected), fixed steps from start.
    step = window if window > 0.0 else spacing
    u = min(max(start, -abs(edge)), abs(edge)) if math.isfinite(start) else est
    if beyond(est, u):  # start must not lie inside the estimate
        u = est
    if accepted(u):
        inner = u
        while True:
            nxt = inner + sign * step
            if beyond(nxt, edge):
                nxt = edge
            if not accepted(nxt):
                outer = nxt
                break
            inner = nxt
    else:
        outer = u
        while True:
            nxt = outer - sign * step
            if beyond(est, nxt) or nxt == est:
                nxt = est
            if accepted(nxt) or nxt == est:
                inner = nxt
                break
            outer = nxt

    def cut_at(u: float):
        return _cut(x1, n1, x2, n2, _to_theta(u, kind), kind, lower)

    while True:
        crossing, rejected_at = _bisect(accepted, inner, outer)
        # Scan the window beyond the crossing for accepted points (islands), outward.
        steps = int(math.ceil(window / spacing))
        points = [crossing + sign * spacing * k for k in range(1, steps + 1)]
        points = [p for p in points if not beyond(p, edge)]
        rejected = [cut_at(rejected_at)]
        hit = None
        for p in points:
            c = cut_at(p)
            if any(_contained(c, r, lower) for r in rejected[-RECENT_REJECTED:]):
                continue
            theta = _to_theta(p, kind)
            if _tail_of_region(n1, n2, theta, kind, c, lower, stop_above=level) > level:
                hit = p
            else:
                rejected.append(c)
        if hit is None:
            return _to_theta(crossing, kind)
        inner = hit
        outer = inner + sign * spacing
        while not beyond(outer, edge) and accepted(outer):
            inner, outer = outer, outer + sign * spacing
        if beyond(outer, edge):
            return edge_value


def interval(
    x1: int, n1: int, x2: int, n2: int, kind: str, alpha: float, alternative: str
) -> Tuple[float, float]:
    """
    Exact unconditional score interval for p1 - p2 (kind DIFFERENCE) or p1 / p2 (RATIO).

    alternative "two-sided": each limit at tail level alpha / 2; "greater": the lower bound at
    alpha, upper end 1 (difference) or inf (ratio); "less": the upper bound at alpha, lower end
    -1 or 0. Limits start from the skewness-corrected score interval at the same level
    (foe.stats.score), which also sets the scan window. Needs n1, n2 > 0.
    """
    from foe.stats.distributions import norm
    from foe.stats.score import score_interval_difference, score_interval_ratio

    level = alpha / 2.0 if alternative == "two-sided" else alpha
    z = float(norm.isf(level))
    if kind == DIFFERENCE:
        def score_limits(zz):
            return score_interval_difference(x1, n1, x2, n2, zz)

        to_u = float
        ends = (-1.0, 1.0)
    else:
        def score_limits(zz):
            return score_interval_ratio(x1, n1, x2, n2, zz)

        to_u = _safe_log
        ends = (0.0, math.inf)
    full, half = score_limits(z), score_limits(z / 2.0)

    def one(side: int) -> float:
        # Scan unit: twice the distance between the score limits at z and z / 2, about the
        # distance from the estimate to the limit, and finite when a count is zero.
        u, u_half = to_u(full[side]), to_u(half[side])
        unit = 2.0 * \
            abs(u - u_half) if math.isfinite(u) and math.isfinite(u_half) else 0.0
        unit = unit if unit > 0.0 else (0.1 if kind == DIFFERENCE else 1.0)
        start = u if math.isfinite(u) else u_half
        return limit(
            x1, n1, x2, n2, kind, side == 0, level, start, WINDOW * unit, SPACING * unit
        )

    low = one(0) if alternative in ("two-sided", "greater") else ends[0]
    high = one(1) if alternative in ("two-sided", "less") else ends[1]
    return low, high


def _safe_log(t: float) -> float:
    if t <= 0.0:
        return -math.inf
    return math.log(t) if math.isfinite(t) else math.inf


def _bisect(accepted: Callable, inner: float, outer: float) -> Tuple[float, float]:
    """Crossing between an accepted inner point and a rejected outer point, to BISECT_XTOL.
    Returns the final bracket (accepted side, rejected side)."""
    while abs(outer - inner) > BISECT_XTOL:
        mid = 0.5 * (inner + outer)
        if accepted(mid):
            inner = mid
        else:
            outer = mid
    return inner, outer


__all__ = [
    "DIFFERENCE",
    "RATIO",
    "interval",
    "limit",
    "nuisance_range",
    "region_cut",
    "restricted_difference",
    "restricted_ratio",
    "score",
    "supremum",
    "tail",
]
