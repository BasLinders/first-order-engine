"""
Calibration cells of Boschloo's exact test (`BoschlooEngine`), roadmap C1.3.

Computed exactly, as the fixed-horizon cells (test_fixed_horizon.py), and held to the band of a
20,000-replicate cell.

- False-positive rate under the null, at most alpha, family-wise over K challengers (Sidak), at
  the grid's base rates, and its largest value over base rates 0.001 to 0.999: an exact test
  claims control at every base rate.
- `ci_diff` (Newcombe's hybrid score interval) and `ci_relative` (MOVER with Wilson limits): each
  finite tail misses the truth at most alpha/2 (two-sided) or alpha (one-sided), at a true lift of
  0%, 10% and 30%. The intervals are not derived from the test.
- Reference rows: how often `ci_diff` and `is_significant` disagree under the null, and how often
  `ci_relative` is undefined.

The rejection region comes from the engine. scipy's Boschloo p-value is a supremum over the
nuisance rate of the probability of tables whose Fisher statistic is at most the observed one, so
it rises with the Fisher statistic, and the region is the set of tables below a threshold. The
threshold is found by bisection with the engine's p-value, and the region is checked against the
engine at random tables. A two-sided p-value is twice the smaller one-sided one, so the two-sided
region is the union of the one-sided regions at alpha/2, checked against the engine as well.

Interval tails listed in SMALL_COUNTS_INTERVALS fail: Newcombe's and MOVER's tails are unequal at
small counts, most with unequal arms, favouring the smaller arm (roadmap C1.10).

Design: docs/dev/design/calibration-gate.md.
"""

import functools
import itertools

import numpy as np
import pytest
from scipy.stats import binom, hypergeom, norm

from _cells import AT_MOST, REFERENCE, cell_id, evaluate_exact, seed_for
from foe.core.models import AlternativeHypothesis, ExperimentInput
from foe.frequentist.boschloo import BoschlooEngine
from foe.frequentist.confidence import (
    compute_mover_relative_interval,
    compute_newcombe_interval,
)
from foe.frequentist.inference import apply_sidak

pytestmark = pytest.mark.calibration

ENGINE = "boschloo"
ALPHA = 0.05
BOSCHLOO = BoschlooEngine()

BASE_RATES = (0.01, 0.05, 0.20)
CONTROL_N = (20, 50, 100)
RATIOS = (0.25, 1.0, 4.0)  # challenger visitors per control visitor
ALTERNATIVES = ("two-sided", "greater", "less")
CHALLENGERS = (1, 3)
LIFTS = (0.0, 0.1, 0.3)
NUISANCE = np.linspace(0.001, 0.999, 999)

DESIGNS = list(itertools.product(CONTROL_N, RATIOS, ALTERNATIVES, CHALLENGERS))
INTERVAL_GRID = list(itertools.product(BASE_RATES, CONTROL_N, RATIOS, LIFTS, ALTERNATIVES))

# Interval tails over the band (exact, so strict): Newcombe's and MOVER's tails are unequal at
# small counts, most with unequal arms, favouring the smaller arm (roadmap C1.10).
SMALL_COUNTS_INTERVALS = {
    (0.01, 20, 4.0, 0.1, 'less', 'ci_diff', 'below'),
    (0.01, 20, 4.0, 0.3, 'less', 'ci_diff', 'below'),
    (0.01, 50, 0.25, 0.0, 'greater', 'ci_diff', 'above'),
    (0.01, 50, 4.0, 0.1, 'less', 'ci_diff', 'below'),
    (0.01, 100, 4.0, 0.0, 'less', 'ci_diff', 'below'),
    (0.01, 100, 4.0, 0.0, 'two-sided', 'ci_diff', 'below'),
    (0.01, 100, 4.0, 0.1, 'two-sided', 'ci_relative', 'below'),
    (0.01, 100, 4.0, 0.3, 'less', 'ci_diff', 'below'),
    (0.01, 100, 4.0, 0.3, 'less', 'ci_relative', 'below'),
    (0.01, 100, 4.0, 0.3, 'two-sided', 'ci_diff', 'below'),
    (0.01, 100, 4.0, 0.3, 'two-sided', 'ci_relative', 'below'),
    (0.05, 20, 0.25, 0.0, 'greater', 'ci_diff', 'above'),
    (0.05, 20, 0.25, 0.1, 'greater', 'ci_diff', 'above'),
    (0.05, 20, 4.0, 0.0, 'less', 'ci_diff', 'below'),
    (0.05, 20, 4.0, 0.1, 'two-sided', 'ci_diff', 'below'),
    (0.05, 20, 4.0, 0.1, 'two-sided', 'ci_relative', 'below'),
    (0.05, 20, 4.0, 0.3, 'less', 'ci_diff', 'below'),
    (0.05, 20, 4.0, 0.3, 'less', 'ci_relative', 'below'),
    (0.05, 20, 4.0, 0.3, 'two-sided', 'ci_diff', 'below'),
    (0.05, 20, 4.0, 0.3, 'two-sided', 'ci_relative', 'below'),
    (0.05, 50, 0.25, 0.0, 'greater', 'ci_diff', 'above'),
    (0.05, 50, 0.25, 0.0, 'two-sided', 'ci_relative', 'above'),
    (0.05, 50, 0.25, 0.3, 'greater', 'ci_diff', 'above'),
    (0.05, 50, 0.25, 0.3, 'two-sided', 'ci_diff', 'above'),
    (0.05, 50, 4.0, 0.0, 'less', 'ci_diff', 'below'),
    (0.05, 50, 4.0, 0.0, 'less', 'ci_relative', 'below'),
    (0.05, 50, 4.0, 0.0, 'two-sided', 'ci_diff', 'below'),
    (0.05, 50, 4.0, 0.0, 'two-sided', 'ci_relative', 'below'),
    (0.05, 50, 4.0, 0.1, 'less', 'ci_diff', 'below'),
    (0.05, 50, 4.0, 0.1, 'less', 'ci_relative', 'below'),
    (0.05, 50, 4.0, 0.1, 'two-sided', 'ci_diff', 'below'),
    (0.05, 50, 4.0, 0.1, 'two-sided', 'ci_relative', 'below'),
    (0.05, 50, 4.0, 0.3, 'less', 'ci_diff', 'below'),
    (0.05, 50, 4.0, 0.3, 'less', 'ci_relative', 'below'),
    (0.05, 50, 4.0, 0.3, 'two-sided', 'ci_diff', 'below'),
    (0.05, 50, 4.0, 0.3, 'two-sided', 'ci_relative', 'below'),
    (0.05, 100, 0.25, 0.0, 'two-sided', 'ci_diff', 'above'),
    (0.05, 100, 0.25, 0.1, 'greater', 'ci_diff', 'above'),
    (0.05, 100, 0.25, 0.1, 'greater', 'ci_relative', 'above'),
    (0.05, 100, 0.25, 0.1, 'two-sided', 'ci_diff', 'above'),
    (0.05, 100, 0.25, 0.1, 'two-sided', 'ci_relative', 'above'),
    (0.05, 100, 0.25, 0.3, 'greater', 'ci_diff', 'above'),
    (0.05, 100, 0.25, 0.3, 'greater', 'ci_relative', 'above'),
    (0.05, 100, 0.25, 0.3, 'two-sided', 'ci_diff', 'above'),
    (0.05, 100, 4.0, 0.0, 'less', 'ci_diff', 'below'),
    (0.05, 100, 4.0, 0.0, 'less', 'ci_relative', 'below'),
    (0.05, 100, 4.0, 0.0, 'two-sided', 'ci_diff', 'below'),
    (0.05, 100, 4.0, 0.0, 'two-sided', 'ci_relative', 'below'),
    (0.05, 100, 4.0, 0.1, 'less', 'ci_diff', 'below'),
    (0.05, 100, 4.0, 0.1, 'two-sided', 'ci_diff', 'below'),
    (0.05, 100, 4.0, 0.1, 'two-sided', 'ci_relative', 'below'),
    (0.05, 100, 4.0, 0.3, 'less', 'ci_relative', 'below'),
    (0.05, 100, 4.0, 0.3, 'two-sided', 'ci_diff', 'below'),
    (0.05, 100, 4.0, 0.3, 'two-sided', 'ci_relative', 'below'),
    (0.2, 20, 0.25, 0.0, 'greater', 'ci_diff', 'above'),
    (0.2, 20, 0.25, 0.0, 'two-sided', 'ci_diff', 'above'),
    (0.2, 20, 0.25, 0.0, 'two-sided', 'ci_relative', 'above'),
    (0.2, 20, 0.25, 0.1, 'greater', 'ci_diff', 'above'),
    (0.2, 20, 0.25, 0.1, 'two-sided', 'ci_diff', 'above'),
    (0.2, 20, 0.25, 0.1, 'two-sided', 'ci_relative', 'above'),
    (0.2, 20, 0.25, 0.3, 'greater', 'ci_diff', 'above'),
    (0.2, 20, 0.25, 0.3, 'greater', 'ci_relative', 'above'),
    (0.2, 20, 0.25, 0.3, 'two-sided', 'ci_diff', 'above'),
    (0.2, 20, 0.25, 0.3, 'two-sided', 'ci_relative', 'above'),
    (0.2, 20, 1.0, 0.3, 'two-sided', 'ci_relative', 'below'),
    (0.2, 20, 4.0, 0.0, 'less', 'ci_diff', 'below'),
    (0.2, 20, 4.0, 0.0, 'less', 'ci_relative', 'below'),
    (0.2, 20, 4.0, 0.0, 'two-sided', 'ci_diff', 'below'),
    (0.2, 20, 4.0, 0.0, 'two-sided', 'ci_relative', 'below'),
    (0.2, 20, 4.0, 0.1, 'less', 'ci_diff', 'below'),
    (0.2, 20, 4.0, 0.1, 'less', 'ci_relative', 'below'),
    (0.2, 20, 4.0, 0.1, 'two-sided', 'ci_diff', 'below'),
    (0.2, 20, 4.0, 0.3, 'less', 'ci_diff', 'below'),
    (0.2, 20, 4.0, 0.3, 'less', 'ci_relative', 'below'),
    (0.2, 20, 4.0, 0.3, 'two-sided', 'ci_diff', 'below'),
    (0.2, 20, 4.0, 0.3, 'two-sided', 'ci_relative', 'below'),
    (0.2, 50, 0.25, 0.0, 'greater', 'ci_diff', 'above'),
    (0.2, 50, 0.25, 0.0, 'greater', 'ci_relative', 'above'),
    (0.2, 50, 0.25, 0.0, 'two-sided', 'ci_diff', 'above'),
    (0.2, 50, 0.25, 0.0, 'two-sided', 'ci_relative', 'above'),
    (0.2, 50, 0.25, 0.1, 'two-sided', 'ci_diff', 'above'),
    (0.2, 50, 0.25, 0.1, 'two-sided', 'ci_relative', 'above'),
    (0.2, 50, 0.25, 0.3, 'greater', 'ci_diff', 'above'),
    (0.2, 50, 0.25, 0.3, 'two-sided', 'ci_diff', 'above'),
    (0.2, 50, 1.0, 0.3, 'less', 'ci_relative', 'below'),
    (0.2, 50, 4.0, 0.0, 'two-sided', 'ci_diff', 'below'),
    (0.2, 50, 4.0, 0.1, 'two-sided', 'ci_diff', 'below'),
    (0.2, 50, 4.0, 0.1, 'two-sided', 'ci_relative', 'below'),
    (0.2, 50, 4.0, 0.3, 'two-sided', 'ci_diff', 'below'),
    (0.2, 100, 0.25, 0.0, 'greater', 'ci_diff', 'above'),
    (0.2, 100, 0.25, 0.0, 'greater', 'ci_relative', 'above'),
    (0.2, 100, 0.25, 0.0, 'two-sided', 'ci_diff', 'above'),
    (0.2, 100, 0.25, 0.1, 'greater', 'ci_diff', 'above'),
    (0.2, 100, 0.25, 0.1, 'greater', 'ci_relative', 'above'),
    (0.2, 100, 0.25, 0.1, 'two-sided', 'ci_diff', 'above'),
    (0.2, 100, 0.25, 0.1, 'two-sided', 'ci_relative', 'above'),
}


def _p_value(x0, n0, x1, n1, side):
    return BOSCHLOO.exact_p_value(int(x0), n0, int(x1), n1, AlternativeHypothesis(side))


def _check(region, n0, n1, side, level, label):
    """The region against the engine's p-value at random tables."""
    rng = np.random.default_rng(seed_for(f"{ENGINE}/region/{label}"))
    for i, j in zip(rng.integers(0, n0 + 1, 12), rng.integers(0, n1 + 1, 12)):
        assert (_p_value(i, n0, j, n1, side) < level) == region[i, j], (label, i, j)


@functools.lru_cache(maxsize=None)
def _greater_region(n0, n1, level):
    """Tables (control count, challenger count) where the 'greater' p-value is below level."""
    x0 = np.arange(n0 + 1)[:, None]
    x1 = np.arange(n1 + 1)[None, :]
    # scipy's statistic for 'greater', challenger in the first column: P(control count <= x0).
    fisher = hypergeom.cdf(x0, n0 + n1, x0 + x1, n0)
    values, first = np.unique(fisher, return_index=True)
    tables = np.column_stack(np.unravel_index(first, fisher.shape))

    def rejects(k):
        return _p_value(tables[k, 0], n0, tables[k, 1], n1, "greater") < level

    lo, hi = -1, len(values) - 1
    assert not rejects(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if rejects(mid):
            lo = mid
        else:
            hi = mid
    if lo < 0:
        region = np.zeros(fisher.shape, dtype=bool)
    else:
        region = fisher <= values[lo] * (1 + 1e-13)  # scipy's tie tolerance
    _check(region, n0, n1, "greater", level, f"greater,{n0},{n1},{level}")
    return region


@functools.lru_cache(maxsize=None)
def _region(n0, n1, alternative, level):
    if alternative == "greater":
        return _greater_region(n0, n1, level)
    if alternative == "less":
        # 'less' is 'greater' with the arms swapped.
        region = _greater_region(n1, n0, level).T
        _check(region, n0, n1, "less", level, f"less,{n0},{n1},{level}")
        return region
    region = _region(n0, n1, "greater", level / 2) | _region(n0, n1, "less", level / 2)
    _check(region, n0, n1, "two-sided", level, f"two-sided,{n0},{n1},{level}")
    return region


def _rate(region, n0, n1, p, k):
    w0 = binom.pmf(np.arange(n0 + 1), n0, p)
    w1 = binom.pmf(np.arange(n1 + 1), n1, p)
    per_control = region.astype(float) @ w1
    return float(w0 @ (1 - (1 - per_control) ** k))


def _design_params():
    for n0, ratio, alternative, k in DESIGNS:
        yield pytest.param(n0, int(n0 * ratio), alternative, k)


@pytest.mark.parametrize("n0,n1,alternative,k", list(_design_params()))
def test_false_positives(calibration_report, n0, n1, alternative, k):
    region = _region(n0, n1, alternative, apply_sidak(ALPHA, k + 1))
    rows = []
    for p in BASE_RATES:
        cid = cell_id(ENGINE, "false_positive_rate", p0=p, n_control=n0, n_challenger=n1,
                      alternative=alternative, k=k)
        rows.append(evaluate_exact(ENGINE, "false_positive_rate", AT_MOST, ALPHA,
                                   _rate(region, n0, n1, p, k), cid))
    worst = max(_rate(region, n0, n1, p, k) for p in NUISANCE)
    cid = cell_id(ENGINE, "false_positive_rate_any_base_rate", n_control=n0, n_challenger=n1,
                  alternative=alternative, k=k)
    rows.append(evaluate_exact(ENGINE, "false_positive_rate_any_base_rate", AT_MOST, ALPHA,
                               worst, cid))
    calibration_report.extend(rows)
    for row in rows:
        assert row.passed, row.message()


def test_engine_uses_the_primitives():
    """run() reports exact_p_value, compute_newcombe_interval and the MOVER interval."""
    data = ExperimentInput(visitors=[50, 12, 12], conversions=[3, 2, 0],
                           alternative=AlternativeHypothesis.GREATER)
    alpha = apply_sidak(ALPHA, 3)
    for result, (x1, n1) in zip(BOSCHLOO.run(data), [(2, 12), (0, 12)]):
        assert result.p_value == _p_value(3, 50, x1, n1, "greater")
        greater = AlternativeHypothesis.GREATER
        assert result.ci_diff == compute_newcombe_interval(3, 50, x1, n1, alpha, greater)
        assert result.ci_relative == compute_mover_relative_interval(3, 50, x1, n1, alpha,
                                                                     greater)


# --- Intervals ------------------------------------------------------------------------------


def _wilson(x, n, level):
    z = norm.isf(level / 2)
    p = x / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


@functools.lru_cache(maxsize=None)
def _intervals(n0, n1, alternative):
    """ci_diff and ci_relative of every table, reproducing the confidence module on arrays."""
    level = ALPHA if alternative == "two-sided" else 2 * ALPHA
    x0 = np.arange(n0 + 1)[:, None].astype(float)
    x1 = np.arange(n1 + 1)[None, :].astype(float)
    p0, p1 = x0 / n0, x1 / n1
    l0, u0 = _wilson(x0, n0, level)
    l1, u1 = _wilson(x1, n1, level)
    shape = (n0 + 1, n1 + 1)
    d = p1 - p0
    lo = np.broadcast_to(np.maximum(d - np.hypot(p1 - l1, u0 - p0), -1.0), shape).copy()
    hi = np.broadcast_to(np.minimum(d + np.hypot(u1 - p1, p0 - l0), 1.0), shape).copy()
    undefined = np.broadcast_to((x0 == 0) | (x1 == 0), shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp0, lp1 = np.log(p0), np.log(p1)
        rlo = np.exp(lp1 - lp0 - np.hypot(lp1 - np.log(l1), np.log(u0) - lp0)) - 1
        rhi = np.exp(lp1 - lp0 + np.hypot(np.log(u1) - lp1, lp0 - np.log(l0))) - 1
    rlo = np.broadcast_to(rlo, shape).copy()
    rhi = np.broadcast_to(rhi, shape).copy()
    if alternative == "greater":
        hi[:] = np.inf
        rhi[:] = np.inf
    elif alternative == "less":
        lo[:] = -np.inf
        rlo[:] = -np.inf
    # The reproduction must match the confidence module.
    alt = AlternativeHypothesis(alternative)
    rng = np.random.default_rng(seed_for(f"{ENGINE}/intervals/{n0},{n1},{alternative}"))
    for i, j in zip(rng.integers(0, n0 + 1, 15), rng.integers(0, n1 + 1, 15)):
        diff = compute_newcombe_interval(int(i), n0, int(j), n1, ALPHA, alt)
        rel = compute_mover_relative_interval(int(i), n0, int(j), n1, ALPHA, alt)
        np.testing.assert_allclose((lo[i, j], hi[i, j]), diff, rtol=1e-9, atol=1e-12)
        assert (rel is None) == undefined[i, j]
        if rel is not None:
            np.testing.assert_allclose((rlo[i, j], rhi[i, j]), rel, rtol=1e-9, atol=1e-12)
    return lo, hi, rlo, rhi, undefined


def _weights(p, lift, n0, n1):
    return np.outer(binom.pmf(np.arange(n0 + 1), n0, p),
                    binom.pmf(np.arange(n1 + 1), n1, p * (1 + lift)))


def _tails(alternative):
    if alternative == "two-sided":
        return (("below", ALPHA / 2), ("above", ALPHA / 2))
    return (("above", ALPHA),) if alternative == "greater" else (("below", ALPHA),)


def _interval_params():
    for p0, n0, ratio, lift, alternative in INTERVAL_GRID:
        for interval in ("ci_diff", "ci_relative"):
            for tail, nominal in _tails(alternative):
                cell = (p0, n0, ratio, lift, alternative, interval, tail)
                marks = ()
                if cell in SMALL_COUNTS_INTERVALS:
                    marks = pytest.mark.xfail(
                        reason="unequal tails at small counts (roadmap C1.10)", strict=True
                    )
                yield pytest.param(*cell, nominal, marks=marks)


@pytest.mark.parametrize(
    "p0,n0,ratio,lift,alternative,interval,tail,nominal", list(_interval_params())
)
def test_interval_tails(
    calibration_report, p0, n0, ratio, lift, alternative, interval, tail, nominal
):
    n1 = int(n0 * ratio)
    lo, hi, rlo, rhi, undefined = _intervals(n0, n1, alternative)
    w = _weights(p0, lift, n0, n1)
    if interval == "ci_diff":
        truth, low, high, defined = p0 * lift, lo, hi, np.ones_like(w, dtype=bool)
    else:
        truth, low, high, defined = lift, rlo, rhi, ~undefined
    missed = (high < truth) if tail == "below" else (low > truth)
    claim = f"{interval}_miss_{tail}"
    cid = cell_id(ENGINE, claim, p0=p0, n_control=n0, ratio=ratio, lift=lift,
                  alternative=alternative)
    row = evaluate_exact(ENGINE, claim, AT_MOST, nominal, float(w[defined & missed].sum()), cid)
    calibration_report.append(row)
    assert row.passed, row.message()


@pytest.mark.parametrize(
    "p0,n0,ratio,alternative", list(itertools.product(BASE_RATES, CONTROL_N, RATIOS, ALTERNATIVES))
)
def test_reference_rows(calibration_report, p0, n0, ratio, alternative):
    """Recorded, not gated: test and interval disagreeing, and an undefined ci_relative."""
    n1 = int(n0 * ratio)
    lo, hi, _, _, undefined = _intervals(n0, n1, alternative)
    w = _weights(p0, 0.0, n0, n1)
    excludes_zero = (lo > 0) | (hi < 0)
    disagree = float(w[_region(n0, n1, alternative, ALPHA) != excludes_zero].sum())
    grid = dict(p0=p0, n_control=n0, ratio=ratio, alternative=alternative)
    calibration_report.extend([
        evaluate_exact(ENGINE, "test_and_ci_diff_disagree", REFERENCE, 0.0, disagree,
                       cell_id(ENGINE, "test_and_ci_diff_disagree", **grid)),
        evaluate_exact(ENGINE, "ci_relative_undefined", REFERENCE, 0.0,
                       float(w[undefined].sum()),
                       cell_id(ENGINE, "ci_relative_undefined", **grid)),
    ])
