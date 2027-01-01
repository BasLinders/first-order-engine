"""
foe.stats.regression_score: the skewness-corrected score of Lin's regression on a binary outcome
(docs/dev/derivations/lin-unequal-arms.md), and run_lin_adjustment's binary route.
"""

import math

import numpy as np
import pandas as pd
import pytest

from foe.core.models import AlternativeHypothesis
from foe.frequentist import FrequentistEngine
from foe.stats.regression_score import (
    binary_arm,
    lin_score_interval_difference,
    lin_score_interval_ratio,
    lin_score_variance,
    lin_score_z,
)
from foe.stats.score import two_sample_score_z

Z975 = 1.959963984540054


def _arms(seed=0, n1=60, n0=240, p1=0.08, p0=0.05):
    rng = np.random.default_rng(seed)
    x1, x0 = rng.poisson(2, n1).astype(float), rng.poisson(2, n0).astype(float)
    y1 = (rng.random(n1) < p1 * (1 + x1) / 3).astype(float)
    y0 = (rng.random(n0) < p0 * (1 + x0) / 3).astype(float)
    xbar = np.concatenate([x1, x0]).mean()
    xs = np.concatenate([x1, x0]) - xbar
    spread = (xs**2).sum() / len(xs) ** 2
    return binary_arm(x1 - xbar, y1), binary_arm(x0 - xbar, y0), spread, (x1 - xbar, y1, x0 - xbar, y0)


@pytest.mark.parametrize("x1,n1,x0,n0", [(3, 50, 10, 200), (0, 40, 5, 160), (12, 100, 12, 100),
                                         (7, 30, 0, 300)])
def test_constant_covariate_reduces_to_the_two_sample_score(x1, n1, x0, n0):
    y1 = np.r_[np.ones(x1), np.zeros(n1 - x1)]
    y0 = np.r_[np.ones(x0), np.zeros(n0 - x0)]
    a1, a0 = binary_arm(np.zeros(n1), y1), binary_arm(np.zeros(n0), y0)
    assert a1.b == 0 and a0.b == 0
    assert lin_score_z(a1, a0, 0.0) == pytest.approx(
        float(two_sample_score_z(x1, n1, x0, n0)), rel=1e-12, abs=1e-14)


def test_arm_fit_matches_least_squares():
    a1, _, _, (x1, y1, _, _) = _arms()
    slope, intercept = np.polyfit(x1, y1, 1)
    assert a1.b == pytest.approx(slope, rel=1e-10)
    assert a1.m == pytest.approx(intercept, rel=1e-10)
    # m = sum c_i y_i over rows (c per group times the group's rows)
    assert (a1.c * a1.w * a1.y).sum() == pytest.approx(a1.m, rel=1e-12)
    assert a1.w.sum() == len(x1)


def test_restricted_fit_is_constrained_least_squares():
    """lin_score_z's restricted fit against a direct KKT solve on the stacked rows."""
    a1, a0, _, (x1, y1, x0, y0) = _arms(seed=4)
    theta, ratio = 0.01, 1.3
    # parameters (m1, b1, m0, b0); constraint m1 - ratio m0 = theta
    X = np.zeros((len(x1) + len(x0), 4))
    X[: len(x1), 0], X[: len(x1), 1] = 1, x1
    X[len(x1):, 2], X[len(x1):, 3] = 1, x0
    y = np.r_[y1, y0]
    c = np.array([1.0, 0.0, -ratio, 0.0])
    kkt = np.block([[2 * X.T @ X, c[:, None]], [c[None, :], np.zeros((1, 1))]])
    sol = np.linalg.solve(kkt, np.r_[2 * X.T @ y, theta])[:4]
    d = a1.m - ratio * a0.m - theta
    lam = d / (a1.a00 + ratio**2 * a0.a00)
    got = [a1.m - a1.a00 * lam, a1.b[0] - a1.a0[0] * lam,
           a0.m + ratio * a0.a00 * lam, a0.b[0] + ratio * a0.a0[0] * lam]
    np.testing.assert_allclose(got, sol, rtol=1e-9, atol=1e-12)


def test_score_decreases_in_theta_and_ratio():
    a1, a0, spread, _ = _arms(seed=2)
    zs = [lin_score_z(a1, a0, t, 1.0, spread) for t in np.linspace(-0.3, 0.3, 61)]
    assert np.all(np.diff(zs) < 0)
    zr = [lin_score_z(a1, a0, 0.0, r, spread) for r in np.exp(np.linspace(-2, 2, 61))]
    assert np.all(np.diff(zr) < 0)


def test_interval_limits_solve_the_score():
    a1, a0, spread, _ = _arms(seed=5)
    low, high = lin_score_interval_difference(a1, a0, Z975, spread)
    assert low < a1.m - a0.m < high
    assert lin_score_z(a1, a0, low, 1.0, spread) == pytest.approx(Z975, abs=1e-9)
    assert lin_score_z(a1, a0, high, 1.0, spread) == pytest.approx(-Z975, abs=1e-9)
    r_low, r_high = lin_score_interval_ratio(a1, a0, Z975, spread)
    assert r_low < a1.m / a0.m < r_high
    assert lin_score_z(a1, a0, 0.0, r_low, spread) == pytest.approx(Z975, abs=1e-9)
    assert lin_score_z(a1, a0, 0.0, r_high, spread) == pytest.approx(-Z975, abs=1e-9)


def test_population_term_adds_variance_only_when_slopes_differ():
    a1, a0, spread, _ = _arms(seed=6)
    without = lin_score_interval_difference(a1, a0, Z975, 0.0)
    with_term = lin_score_interval_difference(a1, a0, Z975, spread)
    assert with_term[0] <= without[0] and with_term[1] >= without[1]
    same = binary_arm(np.zeros(10), np.r_[np.ones(2), np.zeros(8)])
    assert lin_score_z(same, same, 0.1, 1.0, 5.0) == lin_score_z(
        same, same, 0.1, 1.0, 0.0)


def test_no_conversions_anywhere():
    a = binary_arm(np.arange(20.0) - 9.5, np.zeros(20))
    assert lin_score_z(a, a, 0.0) == 0.0
    # Away from 0 the restricted fit has rates above 0, so the limits are finite and
    # symmetric, as Laud's are for 0/n against 0/n.
    low, high = lin_score_interval_difference(a, a, Z975)
    assert -1 < low < 0 < high < 1 and low == pytest.approx(-high, rel=1e-6)


def test_challenger_without_conversions_has_ratio_lower_limit_zero():
    rng = np.random.default_rng(1)
    a1 = binary_arm(rng.normal(size=30), np.zeros(30))
    a0 = binary_arm(rng.normal(size=120), (rng.random(120) < 0.2).astype(float))
    low, high = lin_score_interval_ratio(a1, a0, Z975)
    assert low == 0.0 and 0 < high < math.inf


def _skewed(seed, n=(4000, 4000), slope=0.5, intercept=-5.0):
    """One lognormal covariate and a low rate: many fitted values are negative."""
    rng = np.random.default_rng(seed)
    x = rng.lognormal(0, 1, sum(n))
    y = (rng.random(x.size) < 1 / (1 + np.exp(-(intercept + slope * x)))).astype(float)
    return x - x.mean(), y


def test_variance_is_the_residual_variance_despite_negative_fitted_values():
    """With one arm's rate restricted to itself, V is its residual sum of squares over n^2, up to
    the weights c_i; clipped fitted values gave far more."""
    x, y = _skewed(1)
    a = binary_arm(x, y)  # every row, so xbar is the arm's mean and c_i = 1/n
    slope, intercept = np.polyfit(x, y, 1)
    fitted = intercept + slope * x
    assert (fitted < 0).mean() > 0.2
    n = len(y)
    expected = ((y - fitted) ** 2).sum() / n**2
    got = lin_score_variance(a, a) * (2 * n - 1) / (2 * n) / 2
    assert got == pytest.approx(expected, rel=1e-9)
    clipped = np.clip(fitted, 0, 1)
    assert (clipped * (1 - clipped)).sum() / n**2 > 1.2 * expected


def test_variance_never_falls_below_the_mean_residual_variance():
    """An arm with its conversions far out: the row-weighted variance alone can be negative."""
    worst = np.inf
    for seed in range(300):
        x, y = _skewed(seed, (20, 400), slope=1.0, intercept=-4.0)
        a1, a0 = binary_arm(x[:20], y[:20]), binary_arm(x[20:], y[20:])
        for theta in (-0.3, -0.02, 0.0, 0.02, 0.3):
            v = lin_score_variance(a1, a0, theta)
            assert v >= 0.0 and math.isfinite(lin_score_z(a1, a0, theta))
            worst = min(worst, v)
    assert worst < 1e-3


@pytest.mark.parametrize("seed", range(40))
def test_limits_and_test_agree_with_skewed_covariates(seed):
    x, y = _skewed(seed, (300, 1500))
    a1, a0 = binary_arm(x[:300], y[:300]), binary_arm(x[300:], y[300:])
    spread = (x**2).sum() / x.size**2
    low, high = lin_score_interval_difference(a1, a0, Z975, spread)
    assert low <= a1.m - a0.m <= high
    assert (abs(lin_score_z(a1, a0, 0.0, 1.0, spread)) > Z975) == (low > 0 or high < 0)


def test_swapping_outcomes_mirrors_the_score():
    """Counting the users who did not convert gives the opposite score."""
    x, y = _skewed(5)
    spread = (x**2).sum() / x.size**2
    a1, a0 = binary_arm(x[:4000], y[:4000]), binary_arm(x[4000:], y[4000:])
    b1, b0 = binary_arm(x[:4000], 1 - y[:4000]), binary_arm(x[4000:], 1 - y[4000:])
    for theta in (0.0, 0.01):
        assert lin_score_z(b1, b0, -theta, 1.0, spread) == pytest.approx(
            -lin_score_z(a1, a0, theta, 1.0, spread), rel=1e-7)


def test_engine_adjustment_gains_precision_at_a_low_rate():
    x, y = _skewed(7)
    df = pd.DataFrame({"variant": ["control"] * 4000 + ["B"] * 4000, "pre": x, "y": y})
    (r,) = FrequentistEngine.run_lin_adjustment(df, "y", "pre", control_label="control")
    assert r.variance_ratio < 1.0


def _frame(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    variant = rng.choice(["control", "B"], n, p=[0.8, 0.2])
    pre = rng.poisson(2, n).astype(float)
    y = (rng.random(n) < 0.03 * (1 + pre) / 3).astype(float)
    return pd.DataFrame({"variant": variant, "pre": pre, "y": y})


def test_engine_one_sided_bound_matches_the_score():
    df = _frame()
    two = FrequentistEngine.run_lin_adjustment(
        df, "y", "pre", control_label="control")[0]
    greater = FrequentistEngine.run_lin_adjustment(
        df, "y", "pre", control_label="control", alternative=AlternativeHypothesis.GREATER)[0]
    less = FrequentistEngine.run_lin_adjustment(
        df, "y", "pre", control_label="control", alternative=AlternativeHypothesis.LESS)[0]
    assert math.isinf(greater.ci[1]) and math.isinf(less.ci[0])
    assert greater.ci[0] > two.ci[0] and less.ci[1] < two.ci[1]
    assert min(greater.p_value, less.p_value) == pytest.approx(
        two.p_value / 2, rel=1e-12)
    for r in (two, greater, less):
        assert r.is_significant == (r.ci[0] > 0 or r.ci[1] < 0)


def test_engine_all_zero_outcome():
    df = _frame()
    df["y"] = 0.0
    r = FrequentistEngine.run_lin_adjustment(df, "y", "pre", control_label="control")[0]
    assert r.p_value == 1.0 and not r.is_significant
    assert r.relative_lift is None and r.ci_relative is None


def test_engine_exactly_fit_binary_variant_is_undefined():
    df = _frame()
    m = df["pre"].mean()
    stray = pd.DataFrame({"variant": ["Z", "Z"], "pre": [
                         m - 1.5, m + 1.5], "y": [0.0, 1.0]})
    res = {r.variant: r for r in FrequentistEngine.run_lin_adjustment(
        pd.concat([df, stray], ignore_index=True), "y", "pre", control_label="control")}
    z = res["Z"]
    assert math.isnan(z.std_err) and math.isnan(z.p_value) and z.ci_relative is None
    assert math.isfinite(res["B"].p_value)


# Offsets of the C1.4 note, section 4.1: a continuous outcome is fit around its mean, so a
# constant added to it moves the lift and p only by the rounding of the inputs (at 1e12 the
# p-value moved from 0.0002 to 0.0005 before).
@pytest.mark.parametrize("offset,rel", [(1e6, 1e-8), (1e9, 1e-6), (1e12, 1e-3)])
def test_continuous_outcome_offset_keeps_lift_and_p(offset, rel):
    rng = np.random.default_rng(7)
    n = 2000
    pre = rng.normal(50.0, 10.0, 2 * n)
    y = 100.0 + 0.5 * pre + \
        np.r_[np.zeros(n), np.full(n, 1.2)] + rng.normal(0.0, 10.0, 2 * n)
    df = pd.DataFrame({"variant": ["control"] * n + ["b"] * n, "pre": pre, "y": y})
    base = FrequentistEngine.run_lin_adjustment(
        df, "y", "pre", control_label="control")[0]
    moved = FrequentistEngine.run_lin_adjustment(
        df.assign(y=y + offset), "y", "pre", control_label="control")[0]
    assert moved.absolute_lift == pytest.approx(base.absolute_lift, rel=rel)
    assert moved.p_value == pytest.approx(base.p_value, rel=rel)


def test_lin_values_that_overflow_raise_a_value_error():
    df = pd.DataFrame({"variant": ["control"] * 4 + ["b"] * 4, "pre": np.arange(8.0),
                       "y": [1e200, 2e200, 3e200, 1.5e200] * 2})
    with pytest.raises(ValueError, match="larger unit"):
        FrequentistEngine.run_lin_adjustment(df, "y", "pre", control_label="control")
