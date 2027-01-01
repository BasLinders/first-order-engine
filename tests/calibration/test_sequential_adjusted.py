"""
Calibration cells of the sequential tests of a mean per visitor adjusted for a pre-period
covariate (Lin's interacted estimator with the population term), roadmap B2
(docs/dev/derivations/sequential-means.md, sections 5 and 7.4).

World (``_sequential_means.adjusted_looks``): each visitor has a value v ~ Gamma(k, 1/k),
pre-period purchases Poisson(lam v) and test purchases Poisson(0.05 v), each purchase lognormal
(mean 1, shape sigma); W is pre-period revenue, Y test revenue. k = 0.05 / 0.2 / 1, lam = 0.1 / 1,
sigma = 1 / 1.5, 200 and 1,000 control visitors a day, 28 daily looks, the challenger with as many
visitors as the control or a quarter of them; one challenger, alpha = 0.05 two-sided, 10,000
trajectories a design. The mSPRT uses tau for an MDE of 10% of the mean (0.005 per visitor), the
group-sequential test O'Brien-Fleming-type spending with the information from the units. The
trajectories are scored with the engine's primitive (``foe.stats.adjusted_mean.adjusted_means``);
``test_simulation_matches_the_engine`` checks the statistic against both engines.

Claims (docs/dev/design/calibration-gate.md, section 4):

- false positives, at most alpha, for the mSPRT and the group-sequential test with the
  adjustment: under equal means, the share of trajectories in which any look crosses;
- the slope-change null: the challenger's test purchases are Poisson(0.05), the same mean without
  the link to v, so the arms' slopes differ (k = 0.05 and 0.2, lam = 1, sigma = 1); false
  positives at most alpha with the population term, for both tests;
- interval coverage at a true lift of 10% (equal arms, sigma = 1): the always-valid interval and
  the repeated intervals for the difference and the relative lift (Fieller's, with the arms'
  covariance) miss the truth at some look in at most alpha of trajectories.

Reference rows, recorded but not gated: the unadjusted tests on the same draws, Lin's
fixed-horizon z at the last look, the ratio of the adjusted to the unadjusted variance at the last
look (mean over trajectories), and in the slope-change null the tests without the population term.

Cells in HEAVY_TAILS fail strictly: with a quarter of the visitors in the challenger the
group-sequential test carries the excess of section 7.1 with or without the adjustment (the
unadjusted reference rows show the same rates). NEAR_TOLERANCE cells lie within 5 Monte Carlo
standard errors of the tolerance and can land on either side with other draws.
"""

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from _sequential_means import ALPHA, BUY, STRICT, Designs, _adjusted_arm, adjusted_looks
from foe.core.models import AlternativeHypothesis
from foe.sequential import GSDEngine, GSDSpendingMethod, SequentialEngine
from foe.stats.adjusted_mean import adjusted_means
from foe.stats.distributions import norm
from foe.stats.group_sequential import boundaries
from foe.stats.mixture_sequential import mixture_llr

pytestmark = pytest.mark.calibration

ENGINE = "sequential_adjusted"
REPS = 10_000
CHUNK = 250  # 1,000 visitors a day for 28 days: 7 million visitors an arm per chunk
DAYS = 28
BETA = 0.2
MDE = 0.1 * BUY
TAU = MDE ** 2
BOUND = math.log(1.0 / ALPHA)
LIFT = 0.10
TESTS = ("msprt", "gsd")

KS = (0.05, 0.2, 1.0)
LAMS = (0.1, 1.0)
SIGMAS = (1.0, 1.5)
DAILY = (200, 1_000)
RATIOS = (1.0, 0.25)

DESIGN_GRID = list(itertools.product(KS, LAMS, SIGMAS, DAILY, RATIOS))
FP_GRID = [(t, *c) for t, c in itertools.product(TESTS, DESIGN_GRID)]
SLOPE_GRID = [(t, k, d, r)
               for t, k, d, r in itertools.product(TESTS, (0.05, 0.2), DAILY, RATIOS)]
COVERAGE_GRID = list(itertools.product(KS, LAMS, DAILY))

# Expected failures from the committed run, keyed by (claim, *cell); the estimate follows each
# key. HEAVY_TAILS: more than 5 MC standard errors over the tolerance, every one the
# group-sequential test with a quarter of the visitors in the challenger (the unadjusted test on
# the same draws: 5.5%-10.2%). NEAR_TOLERANCE: more than 1 MC SE above nominal and within 5 MC SE
# of the tolerance, which can land on either side with other draws.
HEAVY_TAILS = {
    ('false_positive_rate', 'gsd', 0.05, 0.1, 1.0, 200, 0.25),  # 0.0893
    ('false_positive_rate', 'gsd', 0.05, 0.1, 1.5, 200, 0.25),  # 0.1002
    ('false_positive_rate', 'gsd', 0.05, 0.1, 1.5, 1000, 0.25),  # 0.0761
    ('false_positive_rate', 'gsd', 0.05, 1.0, 1.0, 200, 0.25),  # 0.0879
    ('false_positive_rate', 'gsd', 0.05, 1.0, 1.5, 200, 0.25),  # 0.1036
    ('false_positive_rate', 'gsd', 0.05, 1.0, 1.5, 1000, 0.25),  # 0.0758
    ('false_positive_rate', 'gsd', 0.2, 0.1, 1.0, 200, 0.25),  # 0.0830
    ('false_positive_rate', 'gsd', 0.2, 0.1, 1.5, 200, 0.25),  # 0.0943
    ('false_positive_rate', 'gsd', 0.2, 0.1, 1.5, 1000, 0.25),  # 0.0778
    ('false_positive_rate', 'gsd', 0.2, 1.0, 1.0, 200, 0.25),  # 0.0829
    ('false_positive_rate', 'gsd', 0.2, 1.0, 1.5, 200, 0.25),  # 0.0940
    ('false_positive_rate', 'gsd', 0.2, 1.0, 1.5, 1000, 0.25),  # 0.0756
    ('false_positive_rate', 'gsd', 1.0, 0.1, 1.0, 200, 0.25),  # 0.0811
    ('false_positive_rate', 'gsd', 1.0, 0.1, 1.5, 200, 0.25),  # 0.1012
    ('false_positive_rate', 'gsd', 1.0, 0.1, 1.5, 1000, 0.25),  # 0.0762
    ('false_positive_rate', 'gsd', 1.0, 1.0, 1.0, 200, 0.25),  # 0.0792
    ('false_positive_rate', 'gsd', 1.0, 1.0, 1.5, 200, 0.25),  # 0.0987
    ('false_positive_rate', 'gsd', 1.0, 1.0, 1.5, 1000, 0.25),  # 0.0783
    ('slope_change_false_positive_rate', 'gsd', 0.05, 200, 0.25),  # 0.0725
    ('slope_change_false_positive_rate', 'gsd', 0.2, 200, 0.25),  # 0.0738
}
NEAR_TOLERANCE = {
    ('false_positive_rate', 'gsd', 0.05, 0.1, 1.0, 1000, 0.25),  # 0.0600
    ('false_positive_rate', 'gsd', 0.05, 1.0, 1.0, 1000, 0.25),  # 0.0672
    ('false_positive_rate', 'gsd', 0.2, 0.1, 1.0, 1000, 0.25),  # 0.0610
    ('false_positive_rate', 'gsd', 0.2, 0.1, 1.0, 1000, 1.0),  # 0.0526
    ('false_positive_rate', 'gsd', 0.2, 1.0, 1.0, 1000, 0.25),  # 0.0598
    ('false_positive_rate', 'gsd', 1.0, 0.1, 1.0, 1000, 0.25),  # 0.0594
    ('false_positive_rate', 'gsd', 1.0, 0.1, 1.0, 1000, 1.0),  # 0.0522
    ('false_positive_rate', 'gsd', 1.0, 1.0, 1.0, 1000, 0.25),  # 0.0627
    ('slope_change_false_positive_rate', 'gsd', 0.05, 1000, 0.25),  # 0.0575
    ('slope_change_false_positive_rate', 'gsd', 0.2, 1000, 0.25),  # 0.0612
}

DESIGNS = Designs()


def _chunks():
    return [min(CHUNK, REPS - i) for i in range(0, REPS, CHUNK)]


def _bounds(units, control_units):
    """The engine's O'Brien-Fleming boundaries with every day a look and t = 1 at the last."""
    info = units * control_units / (units + control_units)
    t = (units + control_units) / (units[-1] + control_units[-1])
    spent = [GSDEngine.lan_demets_alpha_spent(ALPHA, float(x), GSDSpendingMethod.OBRIEN_FLEMING)
             for x in t]
    return boundaries(info, spent, 2)


def _z(diff, variance):
    ok = np.isfinite(variance) & (variance > 0)
    return np.where(ok, diff / np.sqrt(np.where(ok, variance, 1.0)), 0.0)


def _crossings(diff, variance, c):
    """Per trajectory: crossed in the mSPRT, in the group-sequential test, and the fixed-horizon
    z at the last look."""
    msprt = (mixture_llr(diff, variance, TAU) >= BOUND).any(1)
    z = _z(diff, variance)
    gsd = (np.abs(z) >= c).any(1)
    fixed = np.abs(z[:, -1]) >= norm.ppf(1 - ALPHA / 2)
    return np.stack([msprt, gsd, fixed]).sum(1)


@DESIGNS
def _null(k, lam, sigma, daily, ratio, slope_change=False):
    """False-positive shares (mSPRT, GSD, fixed) adjusted, unadjusted and adjusted without the
    population term, and the mean ratio of adjusted to unadjusted variance at the last look."""
    cid = cell_id(ENGINE, "draws", k=k, lam=lam, sigma=sigma, daily=daily, ratio=ratio,
                  slope_change=slope_change)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    hits = np.zeros((3, 3))
    ratios = []
    c = None
    for reps in _chunks():
        looks = adjusted_looks(rng, reps, DAYS, daily, ratio,
                               k, lam, sigma, slope_change)
        if c is None:
            c = _bounds(looks.adjusted.units, looks.adjusted.control_units)
        hits[0] += _crossings(looks.diff, looks.variance, c)
        hits[1] += _crossings(looks.plain.diff, looks.plain.variance, c)
        hits[2] += _crossings(looks.diff, looks.variance_no_term, c)
        ratios.append(looks.variance[:, -1] / looks.plain.variance[:, -1])
    ratios = np.concatenate(ratios)
    return hits / REPS, (float(ratios.mean()), float(ratios.std(ddof=1) / math.sqrt(REPS))), seed


@DESIGNS
def _coverage(k, lam, daily):
    """Shares of trajectories whose interval misses the truth at some look, at a true lift of
    10% with equal arms and sigma 1: always-valid, repeated difference, repeated relative."""
    cid = cell_id(ENGINE, "draws", k=k, lam=lam, sigma=1.0,
                  daily=daily, ratio=1.0, lift=LIFT)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    theta, rho = LIFT * BUY, 1.0 + LIFT
    missed = np.zeros(3)
    c = None
    for reps in _chunks():
        looks = adjusted_looks(rng, reps, DAYS, daily, 1.0, k, lam, 1.0, lift=LIFT)
        a, v = looks.adjusted, looks.variance
        if c is None:
            c = _bounds(a.units, a.control_units)
        always = mixture_llr(looks.diff - theta, v, TAU) >= BOUND
        diff_miss = (looks.diff - theta) ** 2 >= c * c * v
        # Fieller's set {rho : (a - rho b)^2 < c^2 (v_a - 2 rho cov + rho^2 v_b)} misses rho.
        rel_miss = (a.estimate - rho * a.control_estimate) ** 2 >= c * c * (
            a.variance_var - 2.0 * rho * looks.covariance + rho * rho * a.variance_ctrl
        )
        missed += [always.any(1).sum(), diff_miss.any(1).sum(), rel_miss.any(1).sum()]
    return missed / REPS, seed


def _marks(key):
    if key in HEAVY_TAILS:
        return pytest.mark.xfail(
            reason="the unequal-arms excess of B2 §7.1, with or without the adjustment",
            strict=STRICT,
        )
    if key in NEAR_TOLERANCE:
        return pytest.mark.xfail(reason="near the tolerance (B2 §7.4)", strict=False)
    return ()


def _params(claim, names, cells):
    return pytest.mark.parametrize(
        names, [pytest.param(*c, marks=_marks((claim, *c))) for c in cells]
    )


def _record(report, claim, kind, nominal, estimate, seed, se=None, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate(ENGINE, claim, kind, nominal, estimate, REPS, seed, cid, se=se)
    report.append(row)
    assert row.passed is not False, row.message()


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    selected = sum(1 for item in request.session.items if item.module is request.module)
    jobs = [("_null", c) for c in DESIGN_GRID]
    jobs += [("_null", (k, 1.0, 1.0, d, r, True))
             for k, d, r in dict.fromkeys(c[1:] for c in SLOPE_GRID)]
    jobs += [("_coverage", c) for c in COVERAGE_GRID]
    DESIGNS.precompute(jobs, selected, __name__)
    yield


@_params("false_positive_rate", "test,k,lam,sigma,daily,ratio", FP_GRID)
def test_false_positives(calibration_report, test, k, lam, sigma, daily, ratio):
    grid = dict(k=k, lam=lam, sigma=sigma, daily=daily, ratio=ratio)
    rates, (var_ratio, var_se), seed = _null(k, lam, sigma, daily, ratio)
    j = TESTS.index(test)
    _record(calibration_report, "false_positive_rate_unadjusted", REFERENCE, ALPHA,
            rates[1][j], seed, test=test, **grid)
    if test == TESTS[0]:
        _record(calibration_report, "false_positive_rate_fixed_horizon", REFERENCE, ALPHA,
                rates[0][2], seed, **grid)
        _record(calibration_report, "variance_ratio_last_look", REFERENCE, 1.0, var_ratio, seed,
                se=var_se, **grid)
    _record(calibration_report, "false_positive_rate", AT_MOST, ALPHA, rates[0][j], seed,
            test=test, **grid)


@_params("slope_change_false_positive_rate", "test,k,daily,ratio", SLOPE_GRID)
def test_slope_change_null(calibration_report, test, k, daily, ratio):
    grid = dict(k=k, daily=daily, ratio=ratio)
    rates, _, seed = _null(k, 1.0, 1.0, daily, ratio, True)
    j = TESTS.index(test)
    _record(calibration_report, "slope_change_without_population_term", REFERENCE, ALPHA,
            rates[2][j], seed, test=test, **grid)
    if test == TESTS[0]:
        _record(calibration_report, "slope_change_fixed_horizon", REFERENCE, ALPHA, rates[0][2],
                seed, **grid)
        _record(calibration_report, "slope_change_fixed_horizon_without_term", REFERENCE, ALPHA,
                rates[2][2], seed, **grid)
    _record(calibration_report, "slope_change_false_positive_rate", AT_MOST, ALPHA, rates[0][j],
            seed, test=test, **grid)


@_params("always_valid_interval_noncoverage", "k,lam,daily", COVERAGE_GRID)
def test_interval_coverage(calibration_report, k, lam, daily):
    missed, seed = _coverage(k, lam, daily)
    grid = dict(k=k, lam=lam, daily=daily, lift=LIFT)
    _record(calibration_report, "repeated_interval_noncoverage", AT_MOST, ALPHA, missed[1], seed,
            **grid)
    _record(calibration_report, "repeated_relative_interval_noncoverage", AT_MOST, ALPHA,
            missed[2], seed, **grid)
    _record(calibration_report, "always_valid_interval_noncoverage", AT_MOST, ALPHA, missed[0],
            seed, **grid)


def test_simulation_matches_the_engine():
    """The bulk simulation scores trajectories as process_mean_trajectory does: the same
    adjusted estimates, variances, LLR, z, boundaries and statuses."""
    rng = np.random.default_rng(1224)
    days, daily, reps = 12, 300, 4
    ctrl = _adjusted_arm(rng, reps, days, daily, 0.2, 1.0, 1.0, True, 1.0)
    var = _adjusted_arm(rng, reps, days, daily // 2, 0.2, 1.0, 1.0, True, 1.4)
    a = adjusted_means(var, ctrl)
    v = np.maximum(a.variance_var + a.variance_ctrl - 2.0 * a.covariance, 0.0)
    d = a.estimate - a.control_estimate
    c = _bounds(var[0], ctrl[0])
    names = ("units", "sum", "sum_sq", "sum_covariate", "sum_covariate_sq",
             "sum_covariate_cross")
    statuses = set()
    for r in range(reps):
        rows = []
        for label, sums in (("Control", ctrl), ("B", var)):
            for i in range(days):
                row = {n: (int(s[i]) if n == "units" else float(s[r, i]))
                       for n, s in zip(names, sums)}
                rows.append(dict(measurement_date=i, variant_name=label, **row))
        df = pd.DataFrame(rows)
        (m,) = SequentialEngine().process_mean_trajectory(
            df, mde=MDE, alpha=ALPHA, beta=BETA)
        x = m.to_arrays()
        np.testing.assert_allclose(x["observed_diff"], d[r], rtol=1e-9)
        np.testing.assert_allclose(x["variance"], v[r], rtol=1e-9)
        np.testing.assert_allclose(x["llr"], mixture_llr(
            d[r], v[r], TAU), rtol=1e-8, atol=1e-10)
        max_units = int(var[0][-1] + ctrl[0][-1])
        (g,) = GSDEngine().process_mean_trajectory(
            df, alpha=ALPHA, max_units=max_units, alternative=AlternativeHypothesis.TWO_SIDED
        )
        y = g.to_arrays()
        z = _z(d[r], v[r])
        np.testing.assert_allclose(y["z_score"], z, rtol=1e-8)
        crossed = np.abs(z) >= c
        stop = int(crossed.argmax()) if crossed.any() else days - 1
        np.testing.assert_allclose(y["z_bound"][: stop + 1], c[: stop + 1], rtol=1e-9)
        expected = "significant" if crossed.any() else "cap_reached"
        assert y["status"][stop] == expected
        statuses.add(expected)
    assert statuses == {"significant", "cap_reached"}
