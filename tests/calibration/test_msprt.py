"""
Calibration cells of the mixture sequential test (mSPRT), roadmap C1.3.

Binomial daily counts, one look a day, alpha = 0.05, beta = 0.2, 20,000 trajectories per cell.
The trajectories are simulated in bulk and scored with the engine's own statistic and
boundaries (`calculate_llr_vectorized`, `calculate_boundaries`); a separate test checks that
`process_test_trajectory` gives the same statistic and statuses on simulated data.

Claims (docs/dev/design/calibration-gate.md, section 4):

- false positives, at most alpha: under the null, the share of trajectories in which any look
  crosses the upper boundary, family-wise over K challengers (Bonferroni);
- futility error at the MDE, at most beta: with a true difference equal to the MDE (sqrt(tau)),
  the share whose first boundary crossing is the futility boundary.

- always-valid p-value (roadmap C1.17), at most its level: under the null, the share of
  trajectories in which any challenger's p-value falls to s / K or below at some look, for
  s = 0.001, 0.01, 0.1 and 0.2 (s = alpha is the false-positive claim). p <= s / K exactly when
  the LLR reaches log(K / s), so the rows are read from the simulated LLR;
- always-valid interval (C1.17), simultaneous non-coverage at most alpha: the share of
  trajectories whose interval excludes the true difference at some look, at a true relative
  lift of 0 and 20%. The interval excludes theta at a look only if some look so far has
  LLR(theta) >= log(1 / alpha) (the running intersection, or the look's own interval once the
  intersection is empty), so the rows are read from the LLR at the true difference.

Reference rows, recorded but not gated: the futility rate at a quarter of the MDE, and a
fixed-horizon two-proportion z-test checked at every look (peeking).
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe.sequential.engine import SequentialEngine
from foe.sequential.engine import TestType as SequentialTestType
from foe.stats.distributions import norm
from foe.stats.mixture_sequential import mixture_interval_difference, mixture_llr_difference

pytestmark = pytest.mark.calibration

ENGINE = "msprt"
ALPHA = 0.05
BETA = 0.20
REPS = 20_000

BASE_RATES = (0.01, 0.05, 0.20)
DAILY = (20, 200, 2_000)  # control visitors per day
DAYS = (14, 56)
MDE_RELATIVE = (0.10, 0.30)  # MDE as a share of the base rate; tau = MDE**2
RATIOS = (1.0, 0.25)  # challenger visitors per control visitor: 50/50 and 20/80
CHALLENGERS = (1, 3)

TWO_SAMPLE_GRID = list(
    itertools.product(BASE_RATES, DAILY, DAYS, MDE_RELATIVE, RATIOS, CHALLENGERS)
)
SMALL_GRID = list(itertools.product(BASE_RATES, DAILY, DAYS, MDE_RELATIVE))
LEVELS = (0.001, 0.01, 0.1, 0.2)  # always-valid p-value levels besides alpha
LIFTS = (0.0, 0.2)  # true relative lift in the interval cells
INTERVAL_GRID = list(itertools.product(BASE_RATES, DAILY, DAYS, MDE_RELATIVE, LIFTS))


def _cumulative(rng, daily, p, days, shape=()):
    draws = rng.binomial(daily, p, size=(REPS, days) + shape)
    return np.cumsum(draws, axis=1).astype(float)


def _first(mask):
    """Index of the first True along axis 1; the number of looks when there is none."""
    return np.where(mask.any(axis=1), mask.argmax(axis=1), mask.shape[1])


def _two_sample(rng, p0, daily, days, tau, ratio, k, delta):
    """
    LLR per challenger (REPS x days x k), the challenger-0 z-statistic (REPS x days), and the
    boundaries for k challengers.
    """
    dv = max(1, round(daily * ratio))
    n_c = np.broadcast_to(np.arange(1, days + 1) * float(daily), (REPS, days))
    n_v = np.broadcast_to(np.arange(1, days + 1) * float(dv), (REPS, days))
    x_c = _cumulative(rng, daily, p0, days)
    x_v = _cumulative(rng, dv, p0 + delta, days, (k,))
    llr = np.stack(
        [
            SequentialEngine.calculate_llr_vectorized(
                n_var=n_v, x_var=x_v[:, :, j], n_ctrl=n_c, x_ctrl=x_c, tau=tau
            )
            for j in range(k)
        ],
        axis=2,
    )
    pool = (x_c + x_v[:, :, 0]) / (n_c + n_v)
    var = pool * (1 - pool) * (1 / n_c + 1 / n_v)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(var > 0, (x_v[:, :, 0] / n_v - x_c / n_c) / np.sqrt(var), 0.0)
    upper, lower = SequentialEngine.calculate_boundaries(ALPHA, BETA, k)
    return llr, z, upper, lower


def _record(report, claim, kind, nominal, estimate, cid, seed):
    row = evaluate(ENGINE, claim, kind, nominal, estimate, REPS, seed, cid)
    report.append(row)
    assert row.passed is not False, row.message()


@pytest.mark.parametrize("p0,daily,days,mde_rel,ratio,k", TWO_SAMPLE_GRID)
def test_false_positives_two_sample(calibration_report, p0, daily, days, mde_rel, ratio, k):
    grid = dict(p0=p0, daily=daily, days=days, mde_rel=mde_rel, ratio=ratio, k=k)
    cid = cell_id(ENGINE, "false_positive_rate", design="two_sample", **grid)
    seed = seed_for(cid)
    llr, z, upper, _ = _two_sample(
        np.random.default_rng(seed), p0, daily, days, (mde_rel * p0) ** 2, ratio, k, 0.0
    )
    crossed = (llr >= upper).any(axis=(1, 2)).mean()
    _record(calibration_report, "false_positive_rate",
            AT_MOST, ALPHA, crossed, cid, seed)
    _levels(calibration_report, llr.max(axis=(1, 2)),
            k, dict(design="two_sample", **grid), seed)
    if k == 1:
        ref = cell_id(ENGINE, "peeking_fixed_horizon_z", design="two_sample", **grid)
        peeked = (np.abs(z) >= norm.ppf(1 - ALPHA / 2)).any(axis=1).mean()
        _record(calibration_report, "peeking_fixed_horizon_z", REFERENCE, ALPHA, peeked,
                ref, seed)


@pytest.mark.parametrize("p0,daily,days,mde_rel", SMALL_GRID)
def test_false_positives_one_sample(calibration_report, p0, daily, days, mde_rel):
    grid = dict(p0=p0, daily=daily, days=days, mde_rel=mde_rel)
    cid = cell_id(ENGINE, "false_positive_rate", design="one_sample", **grid)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    n = np.broadcast_to(np.arange(1, days + 1) * float(daily), (REPS, days))
    llr = SequentialEngine.calculate_llr_vectorized(
        n_var=n, x_var=_cumulative(rng, daily, p0, days), tau=(mde_rel * p0) ** 2,
        fixed_baseline_cr=p0,
    )
    upper, _ = SequentialEngine.calculate_boundaries(ALPHA, BETA, 1)
    crossed = (llr >= upper).any(axis=1).mean()
    _record(calibration_report, "false_positive_rate",
            AT_MOST, ALPHA, crossed, cid, seed)
    _levels(calibration_report, llr.max(axis=1), 1,
            dict(design="one_sample", **grid), seed)


def _levels(report, max_llr, k, grid, seed):
    """Always-valid p-value rows: P(min over looks and challengers of p <= s / k) <= s."""
    for s in LEVELS:
        cid = cell_id(ENGINE, "always_valid_p_value_level", level=s, **grid)
        share = (np.minimum(1.0, np.exp(-max_llr)) <= s / k).mean()
        _record(report, "always_valid_p_value_level", AT_MOST, s, share, cid, seed)


@pytest.mark.parametrize("p0,daily,days,mde_rel,lift", INTERVAL_GRID)
def test_always_valid_interval_coverage(calibration_report, p0, daily, days, mde_rel, lift):
    grid = dict(p0=p0, daily=daily, days=days, mde_rel=mde_rel, lift=lift)
    cid = cell_id(ENGINE, "always_valid_interval_noncoverage",
                  design="two_sample", **grid)
    seed = seed_for(cid)
    rng = np.random.default_rng(seed)
    theta = lift * p0
    n = np.broadcast_to(np.arange(1, days + 1) * float(daily), (REPS, days))
    x_c = _cumulative(rng, daily, p0, days)
    x_v = _cumulative(rng, daily, p0 + theta, days)
    llr = mixture_llr_difference(x_v, n, x_c, n, theta, (mde_rel * p0) ** 2)
    missed = (llr >= np.log(1.0 / ALPHA)).any(axis=1).mean()
    _record(calibration_report, "always_valid_interval_noncoverage", AT_MOST, ALPHA, missed,
            cid, seed)


@pytest.mark.parametrize("p0,daily,days,mde_rel", SMALL_GRID)
@pytest.mark.parametrize("fraction", (1.0, 0.25))
def test_futility(calibration_report, p0, daily, days, mde_rel, fraction):
    claim = "futility_at_mde" if fraction == 1.0 else "futility_at_quarter_mde"
    kind = AT_MOST if fraction == 1.0 else REFERENCE
    grid = dict(p0=p0, daily=daily, days=days, mde_rel=mde_rel)
    cid = cell_id(ENGINE, claim, design="two_sample", **grid)
    seed = seed_for(cid)
    mde = mde_rel * p0
    llr, _, upper, lower = _two_sample(
        np.random.default_rng(seed), p0, daily, days, mde ** 2, 1.0, 1, fraction * mde
    )
    llr = llr[:, :, 0]
    loser_first = (_first(llr <= lower) < _first(llr >= upper)).mean()
    _record(calibration_report, claim, kind, BETA, loser_first, cid, seed)


def test_simulation_matches_the_engine():
    """The bulk simulation scores trajectories as process_test_trajectory does."""
    rng = np.random.default_rng(1213)
    days, daily, p0, tau = 30, 400, 0.05, 1e-4
    x_c = np.cumsum(rng.binomial(daily, p0, (5, days)), axis=1)
    x_v = np.cumsum(rng.binomial(daily // 2, p0 + 0.01, (5, days)), axis=1)
    n_c = np.arange(1, days + 1) * daily
    n_v = np.arange(1, days + 1) * (daily // 2)
    upper, lower = SequentialEngine.calculate_boundaries(ALPHA, BETA, 1)
    dates = pd.date_range("2026-01-01", periods=days)
    statuses = set()
    for r in range(5):
        df = pd.DataFrame({
            "measurement_date": list(dates) * 2,
            "variant_name": ["Control"] * days + ["B"] * days,
            "visitors": np.r_[n_c, n_v],
            "conversions": np.r_[x_c[r], x_v[r]],
        })
        (traj,) = SequentialEngine().process_test_trajectory(
            df, SequentialTestType.MULTI_SAMPLE, tau=tau, alpha=ALPHA, beta=BETA
        )
        llr = SequentialEngine.calculate_llr_vectorized(
            n_var=n_v.astype(float), x_var=x_v[r].astype(float),
            n_ctrl=n_c.astype(float), x_ctrl=x_c[r].astype(float), tau=tau,
        )
        np.testing.assert_allclose([look.llr for look in traj.looks], llr, rtol=1e-12)
        for look, value in zip(traj.looks, llr):
            if value >= upper:
                expected = "winner" if look.observed_diff > 0 else "significant_loss"
            elif value <= lower:
                expected = "loser"
            else:
                expected = "continue"
            assert look.status == expected
            statuses.add(expected)
    assert {"winner", "continue"} <= statuses


def test_intervals_match_the_engine():
    """The engine's interval excludes theta exactly when some look so far has LLR(theta) at or
    above the boundary, while the running intersection is not empty (the bulk rule above)."""
    rng = np.random.default_rng(1217)
    days, daily, p0, tau = 25, 600, 0.05, 1e-4
    n = np.arange(1, days + 1) * daily
    dates = pd.date_range("2026-01-01", periods=days)
    thetas = np.linspace(-0.03, 0.04, 29)
    for r in range(4):
        x_c = np.cumsum(rng.binomial(daily, p0, days))
        x_v = np.cumsum(rng.binomial(daily, p0 + 0.006 * r, days))
        df = pd.DataFrame({
            "measurement_date": list(dates) * 2,
            "variant_name": ["Control"] * days + ["B"] * days,
            "visitors": np.r_[n, n],
            "conversions": np.r_[x_c, x_v],
        })
        (traj,) = SequentialEngine().process_test_trajectory(
            df, SequentialTestType.MULTI_SAMPLE, tau=tau, alpha=ALPHA, beta=BETA
        )
        bound = traj.looks[0].upper_bound
        llr = mixture_llr_difference(x_v[:, None], n[:, None], x_c[:, None], n[:, None],
                                     thetas[None, :], tau)
        ever = np.maximum.accumulate(llr, axis=0) >= bound
        for i, look in enumerate(traj.looks):
            own = mixture_interval_difference(x_v[i], n[i], x_c[i], n[i], tau, bound)
            outside = (thetas <= look.ci_diff_low) | (thetas >= look.ci_diff_high)
            if (look.ci_diff_low, look.ci_diff_high) == own and i and ever[i].all():
                continue  # the empty-intersection fallback
            np.testing.assert_array_equal(outside, ever[i])
