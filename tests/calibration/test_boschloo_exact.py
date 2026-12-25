"""
Calibration cells of Boschloo's exact test (`BoschlooEngine`), roadmap C1.3.

Computed exactly, as the fixed-horizon cells (test_fixed_horizon.py), and held to the band of a
20,000-replicate cell.

- False-positive rate under the null, at most alpha, family-wise over K challengers (Sidak), at
  the grid's base rates, and its largest value over base rates 0.001 to 0.999: an exact test
  claims control at every base rate.
- `ci_diff` and `ci_relative`, exact unconditional score intervals (roadmap C1.10): each finite
  tail misses the truth at most alpha/2 (two-sided) or alpha (one-sided), at a true lift of 0%,
  10% and 30%. A tail misses where the exact p-value at the truth is at most the level. The cells
  compute that p-value for every table at once on a dense closed grid of NUISANCE_POINTS nuisance
  rates, a lower bound on the engine's supremum, so the miss rate they report is at least the
  accepted set's; spot checks compare with BoschlooEngine. Accepted islands narrower than the
  engine's scan step are not seen here: the ENGINE_INTERVAL design computes the engine's own
  intervals for every table instead. The intervals are not derived from the test.
- Reference row: how often `ci_diff` and `is_significant` disagree under the null.

The rejection region comes from the engine. scipy's Boschloo p-value is a supremum over the
nuisance rate of the probability of tables whose Fisher statistic is at most the observed one, so
it rises with the Fisher statistic, and the region is the set of tables below a threshold. The
threshold is found by bisection with the engine's p-value, and the region is checked against the
engine at random tables. A two-sided p-value is twice the smaller one-sided one, so the two-sided
region is the union of the one-sided regions at alpha/2, checked against the engine as well.

Design: docs/dev/design/calibration-gate.md.
"""

import functools
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from scipy.stats import binom, hypergeom

from _cells import AT_MOST, REFERENCE, cell_id, evaluate_exact, seed_for
from foe.core.models import AlternativeHypothesis, ExperimentInput
from foe.frequentist.boschloo import BoschlooEngine
from foe.frequentist.confidence import compute_exact_intervals
from foe.stats import exact_unconditional as eu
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
INTERVAL_GRID = list(itertools.product(
    BASE_RATES, CONTROL_N, RATIOS, LIFTS, ALTERNATIVES))

NUISANCE_POINTS = 1000
# The engine's own intervals for every table: (control visitors, challenger visitors), two-sided.
ENGINE_INTERVAL = (20, 5)
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))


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
    """run() reports exact_p_value and compute_exact_intervals."""
    data = ExperimentInput(visitors=[50, 12, 12], conversions=[3, 2, 0],
                           alternative=AlternativeHypothesis.GREATER)
    alpha = apply_sidak(ALPHA, 3)
    for result, (x1, n1) in zip(BOSCHLOO.run(data), [(2, 12), (0, 12)]):
        assert result.p_value == _p_value(3, 50, x1, n1, "greater")
        greater = AlternativeHypothesis.GREATER
        assert (result.ci_diff, result.ci_relative) == compute_exact_intervals(
            3, 50, x1, n1, alpha, greater
        )


# --- Intervals ------------------------------------------------------------------------------


def _truths(n0, n1):
    """(kind, theta) of every true value an interval cell of the design needs."""
    diffs = sorted({round(p0 * lift, 12) for p0 in BASE_RATES for lift in LIFTS})
    return [(eu.DIFFERENCE, d) for d in diffs] + [(eu.RATIO, 1 + lift) for lift in LIFTS]


def _all_tails(n0, n1, kind, theta):
    """Exact p-values P_U(theta) and P_L(theta) of every table, as arrays indexed [x0, x1]
    (control, challenger): the observed table's score region, summed over all tables at once in
    score order, maximized over a closed grid of NUISANCE_POINTS nuisance rates."""
    t = eu.score(np.arange(n1 + 1)[:, None], n1,
                 np.arange(n0 + 1)[None, :], n0, theta, kind)
    t = t.ravel()
    order = np.argsort(-t, kind="stable")
    ts = t[order]
    tol = eu.TIE_TOL * np.maximum(1.0, np.abs(ts))
    last = np.searchsorted(-ts, -(ts - tol), side="right") - \
                           1  # T >= t - tol up to here
    first = np.searchsorted(-ts, -(ts + tol), side="left")  # T <= t + tol from here
    lo, hi = eu.nuisance_range(theta, kind)
    q = np.linspace(lo, hi, NUISANCE_POINTS)
    lc1, lc0 = eu._log_choose(n1), eu._log_choose(n0)
    up, down = np.zeros(t.size), np.zeros(t.size)
    for s in range(0, NUISANCE_POINTS, 50):
        qq = q[s:s + 50]
        p1 = qq + theta if kind == eu.DIFFERENCE else qq * theta
        m = eu._pmf_rows(lc1, p1)[:, :, None] * eu._pmf_rows(lc0, qq)[:, None, :]
        c = np.cumsum(m.reshape(len(qq), -1)[:, order], axis=1)
        up = np.maximum(up, c[:, last].max(axis=0))
        before = np.concatenate([np.zeros((len(qq), 1)), c], axis=1)[:, first]
        down = np.maximum(down, (c[:, -1:] - before).max(axis=0))
    out_up, out_down = np.empty_like(up), np.empty_like(down)
    out_up[order], out_down[order] = up, down
    return out_up.reshape(n1 + 1, n0 + 1).T, out_down.reshape(n1 + 1, n0 + 1).T


def _engine_intervals(x0, n0, x1, n1):
    return compute_exact_intervals(x0, n0, x1, n1, ALPHA, AlternativeHypothesis.TWO_SIDED)


_TAILS = {}
_ENGINE = {}


def _tail_jobs():
    designs = sorted({(n0, int(n0 * ratio)) for n0 in CONTROL_N for ratio in RATIOS})
    return [(n0, n1, kind, theta) for n0, n1 in designs for kind, theta in _truths(n0, n1)]


def _engine_jobs():
    n0, n1 = ENGINE_INTERVAL
    return [(x0, n0, x1, n1) for x0 in range(n0 + 1) for x1 in range(n1 + 1)]


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    """When most of the module runs, compute every design's tails, and the engine intervals of
    ENGINE_INTERVAL, in WORKERS processes first. A narrow selection (-k) computes as it goes."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    if WORKERS > 1 and selected > 200:
        jobs = [j for j in _tail_jobs() if j not in _TAILS]
        engine_jobs = [j for j in _engine_jobs() if j not in _ENGINE]
        with ProcessPoolExecutor(WORKERS) as pool:
            futures = [pool.submit(_engine_intervals, *j) for j in engine_jobs]
            for job, result in zip(jobs, pool.map(_all_tails, *zip(*jobs))):
                _TAILS[job] = result
            for job, future in zip(engine_jobs, futures):
                _ENGINE[job] = future.result()
    yield


def _tails_at(n0, n1, kind, theta):
    key = (n0, n1, kind, theta)
    if key not in _TAILS:
        _TAILS[key] = _all_tails(*key)
    return _TAILS[key]


def _weights(p, lift, n0, n1):
    return np.outer(binom.pmf(np.arange(n0 + 1), n0, p),
                    binom.pmf(np.arange(n1 + 1), n1, p * (1 + lift)))


def _tails(alternative):
    if alternative == "two-sided":
        return (("below", ALPHA / 2), ("above", ALPHA / 2))
    return (("above", ALPHA),) if alternative == "greater" else (("below", ALPHA),)


def _truth(interval, p0, lift):
    if interval == "ci_diff":
        return eu.DIFFERENCE, round(p0 * lift, 12)
    return eu.RATIO, 1 + lift


def _interval_params():
    for p0, n0, ratio, lift, alternative in INTERVAL_GRID:
        for interval in ("ci_diff", "ci_relative"):
            for tail, nominal in _tails(alternative):
                yield p0, n0, ratio, lift, alternative, interval, tail, nominal


@pytest.mark.parametrize(
    "p0,n0,ratio,lift,alternative,interval,tail,nominal", list(_interval_params())
)
def test_interval_tails(
    calibration_report, p0, n0, ratio, lift, alternative, interval, tail, nominal
):
    """The interval misses below the truth where P_L(truth) <= level, above where P_U does."""
    n1 = int(n0 * ratio)
    up, down = _tails_at(n0, n1, *_truth(interval, p0, lift))
    missed = (down if tail == "below" else up) <= nominal
    claim = f"{interval}_miss_{tail}"
    cid = cell_id(ENGINE, claim, p0=p0, n_control=n0, ratio=ratio, lift=lift,
                  alternative=alternative)
    w = _weights(p0, lift, n0, n1)
    row = evaluate_exact(ENGINE, claim, AT_MOST, nominal, float(w[missed].sum()), cid)
    calibration_report.append(row)
    assert row.passed, row.message()


@pytest.mark.parametrize("n0, ratio", [(20, 0.25), (50, 4.0), (100, 1.0)])
def test_tails_agree_with_the_engine(n0, ratio):
    """Where the engine's interval excludes a truth, the cells' p-value there is at most the
    level: the cells never count a table as covered that the engine does not cover."""
    n1 = int(n0 * ratio)
    rng = np.random.default_rng(seed_for(f"{ENGINE}/exact-intervals/{n0},{n1}"))
    for x0, x1 in zip(rng.integers(0, n0 // 2 + 1, 3), rng.integers(0, n1 // 2 + 1, 3)):
        ci_diff, ci_rel = _engine_intervals(int(x0), n0, int(x1), n1)
        for kind, theta in _truths(n0, n1):
            low, high = ci_diff if kind == eu.DIFFERENCE else (
                ci_rel[0] + 1, ci_rel[1] + 1)
            up, down = _tails_at(n0, n1, kind, theta)
            if low > theta:
                assert up[x0, x1] <= ALPHA / 2
            if high < theta:
                assert down[x0, x1] <= ALPHA / 2


def _engine_params():
    n0, n1 = ENGINE_INTERVAL
    for p0, lift in itertools.product(BASE_RATES, LIFTS):
        for interval in ("ci_diff", "ci_relative"):
            for tail in ("below", "above"):
                yield p0, lift, interval, tail


@pytest.mark.parametrize("p0,lift,interval,tail", list(_engine_params()))
def test_engine_interval_tails(calibration_report, p0, lift, interval, tail):
    """The engine's own two-sided intervals for every table of ENGINE_INTERVAL: misses include
    any accepted island the limit search skipped."""
    n0, n1 = ENGINE_INTERVAL
    miss = np.zeros((n0 + 1, n1 + 1), dtype=bool)
    kind, theta = _truth(interval, p0, lift)
    for job in _engine_jobs():
        if job not in _ENGINE:
            _ENGINE[job] = _engine_intervals(*job)
        ci_diff, ci_rel = _ENGINE[job]
        low, high = ci_diff if kind == eu.DIFFERENCE else (ci_rel[0] + 1, ci_rel[1] + 1)
        miss[job[0], job[2]] = (high < theta) if tail == "below" else (low > theta)
    claim = f"{interval}_engine_miss_{tail}"
    cid = cell_id(ENGINE, claim, p0=p0, n_control=n0, ratio=n1 / n0, lift=lift,
                  alternative="two-sided")
    w = _weights(p0, lift, n0, n1)
    row = evaluate_exact(ENGINE, claim, AT_MOST, ALPHA / 2, float(w[miss].sum()), cid)
    calibration_report.append(row)
    assert row.passed, row.message()


@pytest.mark.parametrize(
    "p0,n0,ratio,alternative", list(itertools.product(
        BASE_RATES, CONTROL_N, RATIOS, ALTERNATIVES))
)
def test_reference_rows(calibration_report, p0, n0, ratio, alternative):
    """Recorded, not gated: Boschloo's test and ci_diff disagreeing about the null."""
    n1 = int(n0 * ratio)
    up, down = _tails_at(n0, n1, eu.DIFFERENCE, 0.0)
    level = ALPHA / 2 if alternative == "two-sided" else ALPHA
    excludes_zero = np.zeros_like(up, dtype=bool)
    if alternative in ("two-sided", "greater"):
        excludes_zero |= up <= level
    if alternative in ("two-sided", "less"):
        excludes_zero |= down <= level
    w = _weights(p0, 0.0, n0, n1)
    disagree = float(w[_region(n0, n1, alternative, ALPHA) != excludes_zero].sum())
    grid = dict(p0=p0, n_control=n0, ratio=ratio, alternative=alternative)
    calibration_report.append(
        evaluate_exact(ENGINE, "test_and_ci_diff_disagree", REFERENCE, 0.0, disagree,
                       cell_id(ENGINE, "test_and_ci_diff_disagree", **grid))
    )
