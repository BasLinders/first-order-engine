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

Derivation and evidence: docs/dev/derivations/sequential-p-values.md, section 2.
"""

import math
from typing import Tuple

import numpy as np
from scipy.optimize import brentq

from foe.stats.score import difference_restricted_rates

# A limit is searched no closer than this to the end of its range (where a rate is 0 or 1).
_EDGE = 1e-12
_XTOL = 1e-14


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
    x, n, theta = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (x, n, theta)))
    ok = n > 0
    ns = np.where(ok, n, 1.0)
    p = baseline + theta
    llr = mixture_llr(x / ns - p, p * (1.0 - p) / ns, tau)
    return np.where(ok, llr, 0.0)


def _limit(f, bound: float, start: float, end: float) -> float:
    """
    The theta between start and end with f(theta) = bound, where f(start) < bound: the end
    itself when f stays below bound up to it. f rises from start towards end wherever it is
    above 0 (section 2.2 of the note), and bound > 0.
    """
    edge = end - math.copysign(_EDGE, end - start)
    if (edge - start) * (end - start) <= 0 or f(edge) < bound:
        return end
    return brentq(lambda t: f(t) - bound, min(start, edge), max(start, edge), xtol=_XTOL)


def mixture_interval_difference(
    x_var: float, n_var: float, x_ctrl: float, n_ctrl: float, tau: float, bound: float
) -> Tuple[float, float]:
    """
    {theta : LLR(theta) < bound} for the difference p_var - p_ctrl at one look, searched
    outward from the observed difference; within [-1, 1]. ``bound`` is the test's upper
    boundary log(m / alpha), above 0. An empty arm gives (-1, 1).
    """
    if not (n_var > 0 and n_ctrl > 0):
        return -1.0, 1.0
    d = x_var / n_var - x_ctrl / n_ctrl

    def f(t: float) -> float:
        return float(mixture_llr_difference(x_var, n_var, x_ctrl, n_ctrl, t, tau))

    return _limit(f, bound, d, -1.0), _limit(f, bound, d, 1.0)


def mixture_interval_rate(
    x: float, n: float, baseline: float, tau: float, bound: float
) -> Tuple[float, float]:
    """
    {theta : LLR(theta) < bound} for p - baseline at one look, searched outward from the
    observed difference; within [-baseline, 1 - baseline]. n = 0 gives that whole range.
    """
    lo, hi = -baseline, 1.0 - baseline
    if not n > 0:
        return lo, hi
    d = x / n - baseline

    def f(t: float) -> float:
        return float(mixture_llr_rate(x, n, baseline, t, tau))

    return _limit(f, bound, d, lo), _limit(f, bound, d, hi)


__all__ = [
    "mixture_interval_difference",
    "mixture_interval_rate",
    "mixture_llr",
    "mixture_llr_difference",
    "mixture_llr_rate",
]
