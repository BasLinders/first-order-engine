"""
The mixture likelihood ratio of the mixture sequential test (mSPRT) at a hypothesised effect, and
the always-valid confidence interval that inverts it (roadmap item C1.17).

Johari, Pekelis & Walsh, *Always valid inference: bringing sequential analysis to A/B testing*
(arXiv:1512.04922): the mixture likelihood ratio of eq. (7) with a normal mixing distribution of
variance tau, and the always-valid interval of Proposition 1, CI_n = {theta : p_n(theta) > alpha}.
With the p-value p_n(theta) = min(1, min_{j <= n} 1 / Lambda_j(theta)) (Theorem 1), the interval
at look n is the intersection over looks j <= n of {theta : LLR_j(theta) < log(1 / alpha)}.

For the difference theta = p_v - p_c the variance is taken at the restricted maximum-likelihood
rates under p_v - p_c = theta (``foe.stats.score.difference_restricted_rates``); at theta = 0
they are the pooled rate, so LLR(0) is the test's own statistic and the interval excludes 0
exactly when the test crosses. For one rate against a baseline b the variance is
(b + theta)(1 - b - theta) / n.

For a mean or a ratio metric the variance is a plug-in that does not depend on theta, so each
look's set is the closed-form interval of ``mixture_intervals_plugin``
(docs/dev/derivations/sequential-means.md, section 3.3).

Derivation and evidence: docs/dev/derivations/sequential-p-values.md, section 2.
"""

from typing import Tuple

import numpy as np

from foe.stats.score import difference_restricted_rates

# A limit is searched no closer than this to the end of its range (where a rate is 0 or 1).
_EDGE = 1e-12
_XTOL = 1e-14
# Bisection halves a bracket of width at most 2 to _XTOL in 48 steps.
_ITERATIONS = 60


def mixture_llr(diff, variance, tau: float) -> np.ndarray:
    """
    Log of the normal mixture likelihood ratio, elementwise:
    0.5 [log(V / (V + tau)) + diff**2 / V * tau / (V + tau)]. V <= 0 or not finite gives 0.
    """
    diff, variance = np.broadcast_arrays(
        np.asarray(diff, dtype=float), np.asarray(variance, dtype=float)
    )
    ok = np.isfinite(variance) & (variance > 0)
    v = np.where(ok, variance, 1.0)
    llr = 0.5 * (np.log(v / (v + tau)) + diff * diff / v * (tau / (v + tau)))
    return np.where(ok, llr, 0.0)


def mixture_llr_difference(x_var, n_var, x_ctrl, n_ctrl, theta, tau: float) -> np.ndarray:
    """
    LLR for H0: p_var - p_ctrl = theta, elementwise, with the variance at the restricted rates.
    An empty arm gives 0. At theta = 0 it equals the engine's pooled-variance statistic.
    """
    x_var, n_var, x_ctrl, n_ctrl, theta = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (x_var, n_var, x_ctrl, n_ctrl, theta))
    )
    ok = (n_var > 0) & (n_ctrl > 0)
    nv, nc = np.where(ok, n_var, 1.0), np.where(ok, n_ctrl, 1.0)
    p1, p2 = difference_restricted_rates(x_var, nv, x_ctrl, nc, theta)
    variance = p1 * (1.0 - p1) / nv + p2 * (1.0 - p2) / nc
    llr = mixture_llr(x_var / nv - x_ctrl / nc - theta, variance, tau)
    return np.where(ok, llr, 0.0)


def mixture_llr_rate(x, n, baseline: float, theta, tau: float) -> np.ndarray:
    """
    LLR for H0: p - baseline = theta for one rate, elementwise, with the variance
    (baseline + theta)(1 - baseline - theta) / n. n = 0 gives 0. At theta = 0 it equals the
    engine's one-sample statistic.
    """
    x, n, theta = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (x, n, theta)))
    ok = n > 0
    ns = np.where(ok, n, 1.0)
    p = baseline + theta
    llr = mixture_llr(x / ns - p, p * (1.0 - p) / ns, tau)
    return np.where(ok, llr, 0.0)


def _limits(f, args, bound: float, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """
    Elementwise, the theta between start and end with f(theta, *args) = bound, where
    f(start) < bound: the end itself when f stays below bound up to it. f rises from start
    towards end wherever it is above 0 (section 2.2 of the note), and bound > 0, so
    {theta : f(theta) >= bound} on that side is one stretch from the limit to the end.

    Bisection on every element at once, to a bracket of width _XTOL. The inner end of the
    bracket is returned, where f < bound: the interval stays inside {f < bound}, so it excludes
    a point exactly when the test's statistic there has reached the bound.
    """
    start, end = np.broadcast_arrays(np.asarray(
        start, dtype=float), np.asarray(end, dtype=float))
    edge = end - np.copysign(_EDGE, end - start)
    search = ((edge - start) * (end - start) > 0) & (f(edge, *args) >= bound)
    inner, outer = start.copy(), edge.copy()
    for _ in range(_ITERATIONS):
        if not search.any() or np.max(np.abs(outer - inner)[search]) <= _XTOL:
            break
        mid = 0.5 * (inner + outer)
        above = f(mid, *args) >= bound
        outer = np.where(search & above, mid, outer)
        inner = np.where(search & ~above, mid, inner)
    return np.where(search, inner, end)


def mixture_intervals_difference(
    x_var, n_var, x_ctrl, n_ctrl, tau: float, bound: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    {theta : LLR(theta) < bound} for the difference p_var - p_ctrl, elementwise (one element per
    look), searched outward from the observed difference; within [-1, 1]. ``bound`` is the
    test's upper boundary log(m / alpha), above 0. An empty arm gives (-1, 1).
    """
    x_var, n_var, x_ctrl, n_ctrl = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(a, dtype=float)) for a in (x_var, n_var, x_ctrl, n_ctrl))
    )
    ok = (n_var > 0) & (n_ctrl > 0)
    d = np.where(ok, x_var / np.where(ok, n_var, 1.0) - \
                 x_ctrl / np.where(ok, n_ctrl, 1.0), 0.0)

    def f(t, xv, nv, xc, nc):
        return mixture_llr_difference(xv, nv, xc, nc, t, tau)

    args = (x_var, n_var, x_ctrl, n_ctrl)
    return (_limits(f, args, bound, d, np.full_like(d, -1.0)),
            _limits(f, args, bound, d, np.full_like(d, 1.0)))


def mixture_intervals_rate(
    x, n, baseline: float, tau: float, bound: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    {theta : LLR(theta) < bound} for p - baseline, elementwise (one element per look), searched
    outward from the observed difference; within [-baseline, 1 - baseline]. n = 0 gives that
    whole range.
    """
    x, n = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(a, dtype=float)) for a in (x, n)))
    ok = n > 0
    d = np.where(ok, x / np.where(ok, n, 1.0) - baseline, 0.0)

    def f(t, xs, ns):
        return mixture_llr_rate(xs, ns, baseline, t, tau)

    args = (x, n)
    return (_limits(f, args, bound, d, np.full_like(d, -baseline)),
            _limits(f, args, bound, d, np.full_like(d, 1.0 - baseline)))


def mixture_intervals_plugin(diff, variance, tau: float, bound: float):
    """
    {theta : LLR(theta) < bound} at every look when the variance V does not depend on theta
    (a mean or a ratio metric, docs/dev/derivations/sequential-means.md, section 3.3):
    diff +- sqrt(2 V (V + tau) / tau * (bound + log(sqrt((V + tau) / V)))), as arrays (low, high).

    The interval excludes 0 exactly when ``mixture_llr(diff, variance, tau) >= bound``; at a tie
    within rounding the half-width is moved by one unit in the last place so that the two agree.
    V <= 0 or not finite gives the whole line (-inf, inf).
    """
    diff, variance = np.broadcast_arrays(
        np.atleast_1d(np.asarray(diff, dtype=float)),
        np.atleast_1d(np.asarray(variance, dtype=float)),
    )
    ok = np.isfinite(variance) & (variance > 0)
    v = np.where(ok, variance, 1.0)
    half = np.sqrt(2.0 * v * (v + tau) / tau * (bound + 0.5 * np.log((v + tau) / v)))
    crossed = mixture_llr(diff, variance, tau) >= bound
    gap = np.abs(diff)
    half = np.where(crossed & (half >= gap), np.nextafter(gap, 0.0), half)
    half = np.where(~crossed & (half <= gap), np.nextafter(gap, np.inf), half)
    return (np.where(ok, diff - half, -np.inf), np.where(ok, diff + half, np.inf))


def mixture_interval_difference(
    x_var: float, n_var: float, x_ctrl: float, n_ctrl: float, tau: float, bound: float
) -> Tuple[float, float]:
    """``mixture_intervals_difference`` at one look."""
    low, high = mixture_intervals_difference(x_var, n_var, x_ctrl, n_ctrl, tau, bound)
    return float(low[0]), float(high[0])


def mixture_interval_rate(
    x: float, n: float, baseline: float, tau: float, bound: float
) -> Tuple[float, float]:
    """``mixture_intervals_rate`` at one look."""
    low, high = mixture_intervals_rate(x, n, baseline, tau, bound)
    return float(low[0]), float(high[0])


__all__ = [
    "mixture_interval_difference",
    "mixture_interval_rate",
    "mixture_intervals_difference",
    "mixture_intervals_plugin",
    "mixture_intervals_rate",
    "mixture_llr",
    "mixture_llr_difference",
    "mixture_llr_rate",
]
