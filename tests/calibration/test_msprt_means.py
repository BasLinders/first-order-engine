"""
Calibration cells of the mixture sequential test (mSPRT) of a mean per visitor, roadmap B2
(docs/dev/derivations/sequential-means.md, sections 3 and 7.1).

Per-visitor revenue (``_sequential_means``): 5% of visitors buy, spend lognormal or Lomax with
mean 1; daily looks on cumulative sums, one challenger, alpha = 0.05, 10,000 trajectories a
design. tau = (r * 0.05)² for an MDE of r = 10% and 30% of the control's mean per visitor. The
trajectories are scored with the engine's statistic (``mixture_llr`` on the estimates and
Welch variances of ``ratio_estimates``); ``test_simulation_matches_the_engine`` checks it
against ``process_mean_trajectory``.

Claims (docs/dev/design/calibration-gate.md, section 4):

- false positives, at most alpha: under equal means, the share of trajectories in which any
  look crosses log(1 / alpha); tails lognormal (0.5, 0.5), (1, 1), (1.5, 1.5), (0.75, 1.5),
  (1.5, 0.75) and Lomax (0.2, 0.2), (0.3, 0.3), (0.4, 0.4), (0.2, 0.4), (0.4, 0.2) (control,
  challenger), 200 / 2,000 / 10,000 control visitors a day, 14 and 56 days, the challenger
  with as many visitors as the control or a quarter of them;
- always-valid interval, simultaneous non-coverage at most alpha: at a true lift of 10% of the
  mean (equal tails, equal arms, 200 and 2,000 visitors a day), the share of trajectories whose
  interval excludes the true difference at some look. The interval excludes theta at a look only
  if some look so far has LLR(theta) >= log(1 / alpha), so the rows are read from the LLR at
  the true difference.

Reference rows, recorded but not gated: each side of the false crossings (positive and negative
difference), and Welch's fixed-horizon z test checked at every look (peeking).

Cells in HEAVY_TAILS fail strictly: with unequal arms or unequal tails, Welch's statistic is
skewed at these sizes, and no test of a mean that uses the sample alone holds over all such
distributions (section 7.1; C1.11, continuous-means.md section 3.3). Early looks test at the
smallest samples, where the skew is largest. NEAR_TOLERANCE cells lie within 5 Monte Carlo
standard errors of the tolerance and can land on either side with other draws.
"""

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from _sequential_means import ALPHA, BUY, STRICT, Designs, chunks, visitor_looks
from foe.sequential import SequentialEngine
from foe.stats.distributions import norm
from foe.stats.mixture_sequential import mixture_llr

pytestmark = pytest.mark.calibration

ENGINE = "msprt_means"
REPS = 10_000
BETA = 0.2
BOUND = math.log(1.0 / ALPHA)
LIFT = 0.10

TAILS = [("lognormal", s)
          for s in ((0.5, 0.5), (1.0, 1.0), (1.5, 1.5), (0.75, 1.5), (1.5, 0.75))]
TAILS += [("lomax", s)
           for s in ((0.2, 0.2), (0.3, 0.3), (0.4, 0.4), (0.2, 0.4), (0.4, 0.2))]
EQUAL_TAILS = [(f, s) for f, s in TAILS if s[0] == s[1]]
DAILY = (200, 2_000, 10_000)
DAYS = (14, 56)
RATIOS = (1.0, 0.25)
MDES = (0.1, 0.3)

FP_GRID = [(f, s[0], s[1], d, days, r, m)
           for (f, s), d, days, r, m in itertools.product(TAILS, DAILY, DAYS, RATIOS, MDES)]
COVERAGE_GRID = [(f, s[0], s[1], d, days, m)
                 for (f, s), d, days, m in itertools.product(EQUAL_TAILS, (200, 2_000), DAYS, MDES)]

# Expected failures from the committed run, keyed by (claim, *cell); the estimate follows each
# key. HEAVY_TAILS: more than 5 MC standard errors over the tolerance, every one with unequal
# arms or unequal tails. NEAR_TOLERANCE: more than 1 MC SE above nominal and within 5 MC SE of
# the tolerance, which can land on either side with other draws.
HEAVY_TAILS = {
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 10000, 14, 0.25, 0.3),  # 0.0918
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 10000, 56, 0.25, 0.1),  # 0.0803
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 10000, 56, 0.25, 0.3),  # 0.0986
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 200, 14, 0.25, 0.3),  # 0.2097
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 200, 56, 0.25, 0.1),  # 0.0703
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 200, 56, 0.25, 0.3),  # 0.2730
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 200, 56, 1.0, 0.3),  # 0.0753
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 2000, 14, 0.25, 0.3),  # 0.1611
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 2000, 56, 0.25, 0.1),  # 0.0937
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 2000, 56, 0.25, 0.3),  # 0.1947
    ('false_positive_rate', 'lognormal', 1.5, 0.75, 200, 56, 1.0, 0.3),  # 0.0758
    ('false_positive_rate', 'lomax', 0.2, 0.4, 200, 56, 0.25, 0.3),  # 0.1081
    ('false_positive_rate', 'lomax', 0.2, 0.4, 2000, 14, 0.25, 0.3),  # 0.0698
    ('false_positive_rate', 'lomax', 0.2, 0.4, 2000, 56, 0.25, 0.3),  # 0.0858
}
NEAR_TOLERANCE = {
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 10000, 14, 0.25, 0.1),  # 0.0579
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 2000, 14, 0.25, 0.1),  # 0.0636
    ('false_positive_rate', 'lognormal', 0.75, 1.5, 2000, 56, 1.0, 0.3),  # 0.0644
    ('false_positive_rate', 'lognormal', 1.0, 1.0, 200, 56, 0.25, 0.3),  # 0.0569
    ('false_positive_rate', 'lognormal', 1.5, 0.75, 2000, 56, 1.0, 0.3),  # 0.0671
    ('false_positive_rate', 'lognormal', 1.5, 1.5, 200, 56, 0.25, 0.3),  # 0.0535
    ('false_positive_rate', 'lognormal', 1.5, 1.5, 2000, 56, 0.25, 0.3),  # 0.0632
    ('false_positive_rate', 'lomax', 0.2, 0.2, 200, 56, 0.25, 0.3),  # 0.0551
    ('false_positive_rate', 'lomax', 0.2, 0.4, 200, 14, 0.25, 0.3),  # 0.0651
    ('false_positive_rate', 'lomax', 0.3, 0.3, 200, 56, 0.25, 0.3),  # 0.0584
    ('false_positive_rate', 'lomax', 0.4, 0.4, 200, 56, 0.25, 0.3),  # 0.0594
}

DESIGNS = Designs()


def _tau(mde):
    return (mde * BUY) ** 2


@DESIGNS
def _null(family, s0, s1, daily, days, ratio):
    """False-crossing shares per tau (any look, positive side, negative side) and Welch's z
    checked at every look."""
    cid = cell_id(ENGINE, "draws", family=family, s0=s0, s1=s1, daily=daily, days=days,
                  ratio=ratio)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    hits = {m: np.zeros(3) for m in MDES}
    peek = 0
    z_crit = norm.ppf(1 - ALPHA / 2)
    for reps in chunks(REPS):
        looks = visitor_looks(rng, reps, days, daily, ratio, family, (s0, s1))
        d, v = looks.diff, looks.variance
        for m in MDES:
            crossed = mixture_llr(d, v, _tau(m)) >= BOUND
            first = np.where(crossed.any(1), crossed.argmax(1), 0)
            sign = d[np.arange(reps), first]
            any_ = crossed.any(1)
            hits[m] += [any_.sum(), (any_ & (sign > 0)).sum(),
                                 (any_ & (sign < 0)).sum()]
        ok = np.isfinite(v) & (v > 0)
        z = np.where(ok, d / np.sqrt(np.where(ok, v, 1.0)), 0.0)
        peek += int((np.abs(z) >= z_crit).any(1).sum())
    return {m: hits[m] / REPS for m in MDES}, peek / REPS, seed


@DESIGNS
def _coverage(family, s0, s1, daily, days):
    """Share of trajectories with LLR(theta) >= log(1 / alpha) at some look, per tau, at a true
    lift of 10%."""
    cid = cell_id(ENGINE, "draws", family=family, s0=s0, s1=s1, daily=daily, days=days,
                  ratio=1.0, lift=LIFT)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    theta = LIFT * BUY
    missed = {m: 0 for m in MDES}
    for reps in chunks(REPS):
        looks = visitor_looks(rng, reps, days, daily, 1.0, family, (s0, s1), lift=LIFT)
        for m in MDES:
            llr = mixture_llr(looks.diff - theta, looks.variance, _tau(m))
            missed[m] += int((llr >= BOUND).any(1).sum())
    return {m: missed[m] / REPS for m in MDES}, seed


def _marks(key):
    if key in HEAVY_TAILS:
        return pytest.mark.xfail(
            reason="Welch's statistic is skewed with unequal arms or tails (B2 §7.1)",
            strict=STRICT,
        )
    if key in NEAR_TOLERANCE:
        return pytest.mark.xfail(reason="near the tolerance (B2 §7.1)", strict=False)
    return ()


def _params(claim, names, cells):
    return pytest.mark.parametrize(
        names, [pytest.param(*c, marks=_marks((claim, *c))) for c in cells]
    )


def _record(report, claim, kind, nominal, estimate, seed, **grid):
    cid = cell_id(ENGINE, claim, **grid)
    row = evaluate(ENGINE, claim, kind, nominal, estimate, REPS, seed, cid)
    report.append(row)
    assert row.passed is not False, row.message()


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    selected = sum(1 for item in request.session.items if item.module is request.module)
    jobs = [("_null", (f, s0, s1, d, days, r))
            for f, s0, s1, d, days, r in dict.fromkeys(c[:6] for c in FP_GRID)]
    jobs += [("_coverage", c[:5]) for c in dict.fromkeys(c[:5] for c in COVERAGE_GRID)]
    DESIGNS.precompute(jobs, selected, __name__)
    yield


@_params("false_positive_rate", "family,s0,s1,daily,days,ratio,mde", FP_GRID)
def test_false_positives(calibration_report, family, s0, s1, daily, days, ratio, mde):
    grid = dict(family=family, s0=s0, s1=s1, daily=daily,
                days=days, ratio=ratio, mde=mde)
    rates, peek, seed = _null(family, s0, s1, daily, days, ratio)
    for side, rate in (("positive", rates[mde][1]), ("negative", rates[mde][2])):
        _record(calibration_report, "false_crossing_side", REFERENCE, ALPHA / 2, rate, seed,
                side=side, **grid)
    if mde == MDES[0]:
        _record(calibration_report, "peeking_fixed_horizon_z", REFERENCE, ALPHA, peek, seed,
                **{k: v for k, v in grid.items() if k != "mde"})
    _record(calibration_report, "false_positive_rate", AT_MOST, ALPHA, rates[mde][0], seed,
            **grid)


@_params("always_valid_interval_noncoverage", "family,s0,s1,daily,days,mde", COVERAGE_GRID)
def test_always_valid_interval_coverage(calibration_report, family, s0, s1, daily, days, mde):
    missed, seed = _coverage(family, s0, s1, daily, days)
    _record(calibration_report, "always_valid_interval_noncoverage", AT_MOST, ALPHA, missed[mde],
            seed, family=family, s0=s0, s1=s1, daily=daily, days=days, mde=mde, lift=LIFT)


def test_simulation_matches_the_engine():
    """The bulk simulation scores trajectories as process_mean_trajectory does: the same
    estimates, variances, LLR, statuses and interval rule."""
    rng = np.random.default_rng(1223)
    days, daily, mde = 20, 400, 0.01
    looks = visitor_looks(rng, 4, days, daily, 0.5, "lognormal", (1.0, 1.0), lift=0.3)
    for r in range(4):
        # Rebuild each arm's cumulative sums from the simulated estimates and variances.
        rows = []
        for label, n, est, var in (
            ("Control", looks.control_units,
             looks.control_estimate[r], looks.variance_ctrl[r]),
            ("B", looks.units, looks.estimate[r], looks.variance_var[r]),
        ):
            total = est * n
            sq = var * n * (n - 1) + total * total / n
            rows += [dict(measurement_date=i, variant_name=label, units=int(n[i]), sum=total[i],
                          sum_sq=sq[i]) for i in range(days)]
        (traj,) = SequentialEngine().process_mean_trajectory(
            pd.DataFrame(rows), mde=mde, alpha=ALPHA, beta=BETA
        )
        a = traj.to_arrays()
        np.testing.assert_allclose(a["observed_diff"], looks.diff[r], rtol=1e-9)
        np.testing.assert_allclose(a["variance"], looks.variance[r], rtol=1e-9)
        llr = mixture_llr(looks.diff[r], looks.variance[r], mde ** 2)
        np.testing.assert_allclose(a["llr"], llr, rtol=1e-8, atol=1e-10)
        crossed = np.maximum.accumulate(llr) >= BOUND
        np.testing.assert_array_equal(a["always_valid_p_value"] <= ALPHA, crossed)
        theta = 0.3 * BUY
        excluded = (a["ci_diff_low"] >= theta) | (a["ci_diff_high"] <= theta)
        ever = np.maximum.accumulate(mixture_llr(looks.diff[r] - theta, looks.variance[r],
                                                 mde ** 2)) >= BOUND
        assert not (excluded & ~ever).any()
