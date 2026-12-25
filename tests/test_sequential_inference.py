"""
Sequential p-values and confidence intervals (roadmap item C1.17;
docs/dev/derivations/sequential-p-values.md): the mSPRT's always-valid p-value and interval, the
group-sequential test's repeated p-value and interval, and their agreement with the statuses.
"""

import math
import zlib

import numpy as np
import pandas as pd
import pytest

from foe.core.models import AlternativeHypothesis
from foe.core.models.trajectory import GroupSequentialTrajectory, SequentialTrajectory
from foe.sequential import GSDEngine, GSDSpendingMethod, SequentialEngine
from foe.sequential import TestType as SequentialTestType
from foe.sequential.inference import repeated_interval
from foe.stats.group_sequential import (
    MIN_P_VALUE,
    boundaries,
    obrien_fleming_spent,
    pocock_spent,
    repeated_p_value,
)
from foe.stats.mixture_sequential import (
    mixture_interval_difference,
    mixture_interval_rate,
    mixture_intervals_difference,
    mixture_intervals_rate,
    mixture_llr_difference,
    mixture_llr_rate,
)
from foe.stats.sample_tests import rate_score_limit
from foe.stats.score import (
    difference_restricted_rates,
    score_interval_difference,
    score_interval_ratio,
    score_z_difference,
    score_z_difference_array,
)

ALPHA, BETA = 0.05, 0.2
MULTI, ONE = SequentialTestType.MULTI_SAMPLE, SequentialTestType.ONE_SAMPLE


def _frame(control, challengers, daily_c, daily_v, days):
    """Cumulative daily counts: ``control`` and each challenger's conversions per day."""
    rows = []
    arms = [("Control", control, daily_c)] + [
        (f"B{j}", conv, daily_v) for j, conv in enumerate(challengers)
    ]
    for name, conv, daily in arms:
        x = np.cumsum(conv)
        for d in range(days):
            rows.append(dict(measurement_date=d, variant_name=name,
                             visitors=daily * (d + 1), conversions=int(x[d])))
    return pd.DataFrame(rows)


def _random_frame(rng, days=30, daily_c=400, daily_v=300, p=0.05, lifts=(0.01,)):
    control = rng.binomial(daily_c, p, days)
    challengers = [rng.binomial(daily_v, p + lift, days) for lift in lifts]
    return _frame(control, challengers, daily_c, daily_v, days)


# --------------------------------------------------------------------- #
#  Vectorised score and restricted rates
# --------------------------------------------------------------------- #

def test_vectorised_score_matches_the_scalar_one():
    rng = np.random.default_rng(1)
    for _ in range(2_000):
        n1, n2 = (float(v) for v in rng.integers(1, 100_000, 2))
        p = rng.uniform(0, 1)
        x1 = float(rng.binomial(int(n1), p))
        x2 = float(rng.binomial(int(n2), min(1.0, p * rng.uniform(0.5, 1.5))))
        theta = rng.uniform(-0.99, 0.99)
        assert float(score_z_difference_array(x1, n1, x2, n2, theta)) == pytest.approx(
            score_z_difference(x1, n1, x2, n2, theta), rel=1e-12, abs=1e-12)
        p1, p2 = difference_restricted_rates(x1, n1, x2, n2, theta)
        assert float(p1) - float(p2) == pytest.approx(theta,
                     abs=1e-9) or float(p1) in (0, 1)


# --------------------------------------------------------------------- #
#  mSPRT
# --------------------------------------------------------------------- #

def test_llr_at_zero_is_the_engines_statistic():
    rng = np.random.default_rng(2)
    n_v, n_c = rng.integers(1, 20_000, 50).astype(
        float), rng.integers(1, 20_000, 50).astype(float)
    x_v, x_c = rng.binomial(n_v.astype(int), 0.07), rng.binomial(n_c.astype(int), 0.07)
    engine = SequentialEngine.calculate_llr_vectorized(n_v, x_v, n_c, x_c, tau=1e-4)
    np.testing.assert_allclose(mixture_llr_difference(x_v, n_v, x_c, n_c, 0.0, 1e-4), engine,
                               rtol=1e-10, atol=1e-12)
    one = SequentialEngine.calculate_llr_vectorized(
        n_v, x_v, tau=1e-4, fixed_baseline_cr=0.06)
    np.testing.assert_allclose(mixture_llr_rate(x_v, n_v, 0.06, 0.0, 1e-4), one,
                               rtol=1e-10, atol=1e-12)


def test_each_looks_set_is_an_interval_with_the_bound_at_its_ends():
    rng = np.random.default_rng(3)
    bound = math.log(20)
    for _ in range(40):
        p = rng.choice([0.01, 0.05, 0.3])
        n_v, n_c = (float(v) for v in rng.integers(30, 20_000, 2))
        x_v, x_c = float(rng.binomial(int(n_v), p)), float(rng.binomial(int(n_c), p))
        tau = (0.2 * p) ** 2
        lo, hi = mixture_interval_difference(x_v, n_v, x_c, n_c, tau, bound)
        grid = np.linspace(-0.999, 0.999, 2_001)
        inside = mixture_llr_difference(x_v, n_v, x_c, n_c, grid, tau) < bound
        assert np.array_equal(inside, (grid > lo) & (grid < hi)) or \
            np.sum(inside != ((grid > lo) & (grid < hi))) <= 2
        for end in (lo, hi):
            if abs(end) < 1:
                assert float(mixture_llr_difference(x_v, n_v, x_c, n_c, end, tau)) == \
                    pytest.approx(bound, abs=1e-8)


def test_all_looks_at_once_equal_each_look_and_stay_below_the_bound():
    rng = np.random.default_rng(11)
    bound = math.log(40)
    n_v = rng.integers(0, 30_000, 60).astype(float)
    n_c = rng.integers(0, 30_000, 60).astype(float)
    x_v, x_c = rng.binomial(n_v.astype(int), 0.04), rng.binomial(n_c.astype(int), 0.05)
    tau = 1e-4
    low, high = mixture_intervals_difference(x_v, n_v, x_c, n_c, tau, bound)
    for i in range(60):
        assert (low[i], high[i]) == mixture_interval_difference(x_v[i], n_v[i], x_c[i], n_c[i],
                                                                tau, bound)
        for end in (low[i], high[i]):
            assert float(mixture_llr_difference(
                x_v[i], n_v[i], x_c[i], n_c[i], end, tau)) < bound
    low, high = mixture_intervals_rate(x_v, n_v, 0.05, tau, bound)
    for i in range(60):
        assert (low[i], high[i]) == mixture_interval_rate(
            x_v[i], n_v[i], 0.05, tau, bound)
        for end in (low[i], high[i]):
            assert float(mixture_llr_rate(x_v[i], n_v[i], 0.05, end, tau)) < bound


def test_one_sample_interval_stays_in_range():
    lo, hi = mixture_interval_rate(3, 40, 0.1, 1e-3, math.log(20))
    assert -0.1 <= lo < 3 / 40 - 0.1 < hi <= 0.9
    assert mixture_interval_rate(0, 0, 0.1, 1e-3, 3.0) == (-0.1, 0.9)
    assert mixture_interval_difference(1, 10, 0, 0, 1e-3, 3.0) == (-1.0, 1.0)


@pytest.mark.parametrize("k", (1, 2))
def test_msprt_p_value_and_interval_agree_with_the_first_crossing(k):
    rng = np.random.default_rng(4 + k)
    seen = set()
    for _ in range(12):
        df = _random_frame(rng, lifts=(0.012,) * k)
        trajs = SequentialEngine().process_test_trajectory(
            df, MULTI, tau=1e-4, alpha=ALPHA, beta=BETA, num_variants=k
        )
        for traj in trajs:
            level = traj.analysis_settings.alpha_per_comparison
            llr = np.array([look.llr for look in traj.looks])
            p = np.array([look.always_valid_p_value for look in traj.looks])
            np.testing.assert_allclose(
                p, np.minimum.accumulate(np.minimum(1, np.exp(-llr))))
            crossed = np.maximum.accumulate(llr) >= traj.looks[0].upper_bound
            assert np.array_equal(p <= level, crossed)
            low = np.array([look.ci_diff_low for look in traj.looks])
            high = np.array([look.ci_diff_high for look in traj.looks])
            assert np.all(low <= high)
            assert np.array_equal((low > 0) | (high < 0), crossed)
            assert np.all(np.diff(low) >= -1e-15) and np.all(np.diff(high) <= 1e-15)
            seen |= set(crossed)
    assert seen == {True, False}


def test_empty_intersection_falls_back_to_the_looks_own_interval():
    days, daily = 30, 4_000
    control = np.full(days, 200)                       # 5%
    first = np.r_[np.full(15, 320), np.full(15, 80)]   # 8%, then 2%
    df = _frame(control, [first], daily, daily, days)
    (traj,) = SequentialEngine().process_test_trajectory(df, MULTI, tau=1e-4, alpha=ALPHA,
                                                         beta=BETA)
    bound = traj.looks[0].upper_bound
    own = [mixture_interval_difference(lk.conversions, lk.visitors, lk.control_conversions,
                                       lk.control_visitors, 1e-4, bound) for lk in traj.looks]
    running_low = np.maximum.accumulate([o[0] for o in own])
    running_high = np.minimum.accumulate([o[1] for o in own])
    empty = running_low > running_high
    assert empty.any() and not empty[0]
    for look, o, e, lo, hi in zip(traj.looks, own, empty, running_low, running_high):
        expected = o if e else (lo, hi)
        assert (look.ci_diff_low, look.ci_diff_high) == pytest.approx(expected)


def test_msprt_one_sample():
    rng = np.random.default_rng(6)
    days, daily = 20, 500
    x = np.cumsum(rng.binomial(daily, 0.12, days))
    df = pd.DataFrame(dict(measurement_date=range(days), variant_name="B",
                           visitors=daily * np.arange(1, days + 1), conversions=x))
    (traj,) = SequentialEngine().process_test_trajectory(df, ONE, tau=1e-3, alpha=ALPHA,
                                                         beta=BETA, baseline_cr=0.1)
    for look in traj.looks:
        assert -0.1 <= look.ci_diff_low <= look.observed_diff <= look.ci_diff_high <= 0.9
    crossed = np.maximum.accumulate(
        [lk.llr for lk in traj.looks]) >= traj.looks[0].upper_bound
    excl = [(lk.ci_diff_low > 0 or lk.ci_diff_high < 0) for lk in traj.looks]
    assert list(crossed) == excl


# --------------------------------------------------------------------- #
#  Group-sequential: repeated p-value
# --------------------------------------------------------------------- #

def _of(t):
    return lambda a: [2 * obrien_fleming_spent(x, a / 2) for x in t]


def test_repeated_p_value_solves_the_boundary_equation():
    info = np.array([1.0, 2.0, 3.0, 4.0])
    t = info / 4
    for k, z in enumerate([1.2, 1.9, 2.3, 2.1]):
        p = repeated_p_value(info[: k + 1], _of(t[: k + 1]), z)
        assert boundaries(info[: k + 1], _of(t[: k + 1])(p)
                          )[-1] == pytest.approx(z, rel=1e-6)
    # Worked example of the derivation note, section 3.3.
    got = [repeated_p_value(info[: k + 1], _of(t[: k + 1]), z)
           for k, z in enumerate([1.2, 1.9, 2.3, 2.1])]
    assert got == pytest.approx([0.8615, 0.2470, 0.0566, 0.0403], abs=1e-4)
    poc = [repeated_p_value(info[: k + 1], lambda a, k=k: [pocock_spent(x, a) for x in t[: k + 1]],
                            z) for k, z in enumerate([1.2, 1.9, 2.3, 2.1])]
    assert poc == pytest.approx([0.6440, 0.1466, 0.0575, 0.0873], abs=1e-4)


def test_repeated_p_value_ends():
    t = np.array([0.001])
    assert repeated_p_value([1.0], _of(t), 0.5) == 1.0       # no rejection at alpha = 1
    assert repeated_p_value([1.0], lambda a: [a], 40.0) == pytest.approx(MIN_P_VALUE)
    one_sided = repeated_p_value([1.0, 2.0], lambda a: [a / 2, a], -1.0, sides=1)
    assert one_sided == 1.0                                  # beyond the one-sided cap


@pytest.mark.parametrize("method", ("obrien_fleming", "pocock"))
@pytest.mark.parametrize("alternative", ("two-sided", "greater", "less"))
@pytest.mark.parametrize("k", (1, 2))
def test_repeated_p_value_agrees_with_the_status(method, alternative, k):
    # A seed from the parameters that does not depend on PYTHONHASHSEED: hash() of strings
    # differs per process, and a draw with only significant trajectories failed the last check.
    rng = np.random.default_rng(zlib.crc32(f"{method}/{alternative}/{k}".encode()))
    seen = set()
    for r in range(6):
        lift = 0.02 if alternative != "less" else -0.02
        df = _random_frame(rng, days=14, lifts=(lift * (r % 3) / 2,) * k)
        trajs = GSDEngine().process_test_trajectory(
            df, MULTI, ALPHA, 700 * 14 * (k + 1) // 2 + 1,
            spending_method=GSDSpendingMethod(method),
            alternative=AlternativeHypothesis(alternative),
        )
        for traj in trajs:
            level = traj.analysis_settings.alpha_per_comparison
            significant = traj.final.status == "significant"
            assert (traj.repeated_p_value <= level) == significant
            seen.add(significant)
    assert seen == {True, False}


# --------------------------------------------------------------------- #
#  Group-sequential: repeated interval
# --------------------------------------------------------------------- #

def test_repeated_interval_is_the_score_interval_at_the_boundary():
    rng = np.random.default_rng(8)
    df = _random_frame(rng, days=20, lifts=(0.015,))
    (traj,) = GSDEngine().process_test_trajectory(df, MULTI, ALPHA, 700 * 20 + 1)
    seen = set()
    for look in traj.looks:
        if not math.isfinite(look.z_bound):
            assert (look.ci_diff_low, look.ci_diff_high) == (-1.0, 1.0)
            assert (look.ci_relative_low, look.ci_relative_high) == (-1.0, math.inf)
            continue
        if look.status == "significant":
            break
        args = (look.conversions, look.visitors, look.control_conversions,
                look.control_visitors, look.z_bound)
        assert (look.ci_diff_low, look.ci_diff_high) == pytest.approx(
            score_interval_difference(*args))
        r_lo, r_hi = score_interval_ratio(*args)
        assert (look.ci_relative_low, look.ci_relative_high) == pytest.approx(
            (r_lo - 1, r_hi - 1))
        seen.add(look.status)
    assert "continue" in seen


@pytest.mark.parametrize("alternative", ("two-sided", "greater", "less"))
def test_repeated_interval_excludes_zero_exactly_when_significant(alternative):
    rng = np.random.default_rng(9)
    seen = set()
    for r in range(10):
        lift = (0.02 if alternative != "less" else -0.02) * (r % 2)
        df = _random_frame(rng, days=14, lifts=(lift,))
        (traj,) = GSDEngine().process_test_trajectory(
            df, MULTI, ALPHA, 700 * 14 + 1, alternative=AlternativeHypothesis(alternative)
        )
        for look in traj.looks:
            excl = look.ci_diff_low > 0 or look.ci_diff_high < 0
            assert excl == (look.status == "significant")
            rel = look.ci_relative_low > 0 or look.ci_relative_high < 0
            assert rel == (look.status == "significant")
            if alternative == "greater":
                assert (look.ci_diff_high, look.ci_relative_high) == (1.0, math.inf)
            if alternative == "less":
                assert (look.ci_diff_low, look.ci_relative_low) == (-1.0, -1.0)
            seen.add(excl)
    assert seen == {True, False}


def test_rows_after_the_stop_repeat_the_stopping_look():
    days, daily = 20, 2_000
    df = _frame(np.full(days, 100), [np.full(days, 160)], daily, daily, days)
    (traj,) = GSDEngine().process_test_trajectory(df, MULTI, ALPHA, 2 * daily * days)
    j = next(i for i, lk in enumerate(traj.looks) if lk.status == "significant")
    assert j < days - 1
    keys = ("ci_diff_low", "ci_diff_high", "ci_relative_low", "ci_relative_high")
    for look in traj.looks[j + 1:]:
        assert all(getattr(look, k) == getattr(traj.looks[j], k) for k in keys)
    assert traj.repeated_p_value <= traj.analysis_settings.alpha_per_comparison


def test_one_sample_repeated_interval():
    lo, hi, rlo, rhi = repeated_interval(30, 200, None, None, 0.1, 2.5, "two-sided")
    assert lo == pytest.approx(rate_score_limit(30, 200, 2.5, "lower") - 0.1)
    assert hi == pytest.approx(rate_score_limit(30, 200, 2.5, "upper") - 0.1)
    assert (rlo, rhi) == pytest.approx(((lo + 0.1) / 0.1 - 1, (hi + 0.1) / 0.1 - 1))
    assert repeated_interval(30, 200, None, None, 0.1, math.inf, "greater") == \
        pytest.approx((-0.1, 0.9, -1.0, 9.0))


# --------------------------------------------------------------------- #
#  Contract
# --------------------------------------------------------------------- #

def test_json_round_trip_and_arrays():
    rng = np.random.default_rng(10)
    df = _random_frame(rng, days=10)
    (seq,) = SequentialEngine().process_test_trajectory(df, MULTI, tau=1e-4, alpha=ALPHA,
                                                        beta=BETA)
    (gsd,) = GSDEngine().process_test_trajectory(df, MULTI, ALPHA, 700 * 10 + 1,
                                                 alternative=AlternativeHypothesis.GREATER)
    for traj in (seq, gsd):
        assert type(traj).model_validate_json(traj.model_dump_json()) == traj
    arrays = gsd.to_arrays()
    # open side of a one-sided test
    assert np.isinf(arrays["ci_relative_high"]).all()
    assert arrays["ci_diff_low"].dtype == float and not np.isnan(
        arrays["ci_diff_low"]).any()


def test_results_saved_before_the_fields_still_load():
    rng = np.random.default_rng(11)
    df = _random_frame(rng, days=5)
    (seq,) = SequentialEngine().process_test_trajectory(df, MULTI, tau=1e-4, alpha=ALPHA,
                                                        beta=BETA)
    (gsd,) = GSDEngine().process_test_trajectory(df, MULTI, ALPHA, 700 * 5 + 1)
    for traj, cls, fields in (
        (seq, SequentialTrajectory, ("always_valid_p_value", "ci_diff_low", "ci_diff_high")),
        (gsd, GroupSequentialTrajectory,
         ("ci_diff_low", "ci_diff_high", "ci_relative_low", "ci_relative_high")),
    ):
        data = traj.model_dump(mode="json")
        data.pop("repeated_p_value", None)
        for look in data["looks"]:
            for f in fields:
                look.pop(f)
        old = cls.model_validate(data)
        assert all(np.isnan(old.to_arrays()[f]).all() for f in fields)
