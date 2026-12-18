"""
Skewness-corrected score intervals for the difference and the ratio of two rates, and
run_synthesis's score test (roadmap item C1.10; docs/dev/derivations/fixed-horizon-score.md).
"""

import math

import numpy as np
import pytest

from foe.core.models import AlternativeHypothesis, ExperimentInput
from foe.frequentist.engine import run_synthesis
from foe.stats.distributions import norm
from foe.stats.score import (
    score_interval_difference,
    score_interval_ratio,
    score_z_difference,
    score_z_ratio,
    two_sample_score_z,
)

Z95 = norm.ppf(0.975)

# Laud (2017), Table 2: SCAS 95% intervals, binomial RD and RR (group 1 first).
LAUD_TABLE_2 = [
    ((12, 16, 1, 16), (0.386, 0.878), (2.648, 204.300)),
    ((19, 29, 22, 30), (-0.312, 0.160), (0.613, 1.271)),
    ((5, 56, 0, 29), (-0.019, 0.187), (0.770, math.inf)),
]


@pytest.mark.parametrize("counts,rd,rr", LAUD_TABLE_2)
def test_laud_table_2(counts, rd, rr):
    low, high = score_interval_difference(*counts, Z95)
    assert (round(low, 3), round(high, 3)) == rd
    low, high = score_interval_ratio(*counts, Z95)
    assert round(low, 3) == rr[0]
    assert (high == math.inf) if rr[1] == math.inf else round(high, 3) == rr[1]


@pytest.mark.parametrize("x1,n1,x2,n2", [(8, 70, 14, 280), (35, 1400, 112, 5600), (0, 40, 3, 90)])
def test_score_at_the_null_is_the_test_statistic(x1, n1, x2, n2):
    z = float(two_sample_score_z(x1, n1, x2, n2))
    assert score_z_difference(x1, n1, x2, n2, 0.0) == pytest.approx(z, abs=1e-9)
    assert score_z_ratio(x1, n1, x2, n2, 1.0) == pytest.approx(z, abs=1e-12)


def test_intervals_agree_with_the_test():
    rng = np.random.default_rng(20261215)
    for _ in range(400):
        n1, n2 = (int(v) for v in rng.integers(2, 3000, 2))
        p = rng.uniform(0.0, 0.6)
        x1, x2 = int(rng.binomial(n1, p)), int(rng.binomial(n2, p))
        z = float(two_sample_score_z(x1, n1, x2, n2))
        low, high = score_interval_difference(x1, n1, x2, n2, Z95)
        assert (low > 0 or high < 0) == (abs(z) > Z95)
        if x2 > 0:
            low, high = score_interval_ratio(x1, n1, x2, n2, Z95)
            assert (low > 1 or high < 1) == (abs(z) > Z95)


def test_swapping_arms_mirrors_the_limits():
    low, high = score_interval_difference(30, 400, 50, 1600, Z95)
    low2, high2 = score_interval_difference(50, 1600, 30, 400, Z95)
    assert (low2, high2) == pytest.approx((-high, -low), abs=1e-10)
    low, high = score_interval_ratio(30, 400, 50, 1600, Z95)
    low2, high2 = score_interval_ratio(50, 1600, 30, 400, Z95)
    assert (low2, high2) == pytest.approx((1 / high, 1 / low), rel=1e-9)


def test_score_decreases_in_theta():
    thetas = np.linspace(-0.95, 0.95, 191)
    zs = [score_z_difference(12, 300, 40, 1200, t) for t in thetas]
    assert np.all(np.diff(zs) < 0)
    zs = [score_z_ratio(12, 300, 40, 1200, t) for t in np.exp(np.linspace(-5, 5, 101))]
    assert np.all(np.diff(zs) < 0)


def test_zero_counts():
    # No challenger conversions: ratio from 0; no control conversions: ratio up to inf.
    assert score_interval_ratio(0, 100, 5, 100, Z95)[0] == 0.0
    assert score_interval_ratio(5, 100, 0, 100, Z95)[1] == math.inf
    # Both arms at 0%: the intervals stay defined and contain 0.
    low, high = score_interval_difference(0, 50, 0, 60, Z95)
    assert -1 < low < 0 < high < 1
    # Opposite extremes reach the edge of the parameter space.
    low, high = score_interval_difference(50, 50, 0, 50, Z95)
    assert 0 < low < high == 1.0


def test_reduction_factor_keeps_the_standardized_skewness():
    # phi scales V by phi and mu3 by phi**1.5, so Z(theta) solves eq. (3) with S / sqrt(phi).
    x1, n1, x2, n2, phi = 12, 300, 40, 1200, 0.6
    plain = float(two_sample_score_z(x1, n1, x2, n2))
    scaled = float(two_sample_score_z(x1, n1, x2, n2, phi))
    assert abs(scaled) > abs(plain)
    low, high = score_interval_difference(x1, n1, x2, n2, Z95, phi)
    low1, high1 = score_interval_difference(x1, n1, x2, n2, Z95)
    assert high - low < high1 - low1
    assert score_z_difference(x1, n1, x2, n2, 0.0, phi) == pytest.approx(scaled, abs=1e-9)


@pytest.mark.parametrize("alternative", list(AlternativeHypothesis))
def test_run_synthesis_uses_the_score_test_and_intervals(alternative):
    data = ExperimentInput(visitors=[5000, 1250], conversions=[50, 6], alternative=alternative)
    r = run_synthesis(data)[0]
    z = float(two_sample_score_z(6, 1250, 50, 5000))
    expected = {
        AlternativeHypothesis.GREATER: norm.sf(z),
        AlternativeHypothesis.LESS: norm.cdf(z),
        AlternativeHypothesis.TWO_SIDED: 2 * norm.sf(abs(z)),
    }[alternative]
    assert r.p_value == pytest.approx(expected, rel=1e-12)
    two_sided = alternative == AlternativeHypothesis.TWO_SIDED
    zc = Z95 if two_sided else norm.ppf(0.95)
    low, high = score_interval_difference(6, 1250, 50, 5000, zc)
    r_low, r_high = score_interval_ratio(6, 1250, 50, 5000, zc)
    if alternative == AlternativeHypothesis.GREATER:
        high, r_high = math.inf, math.inf
    if alternative == AlternativeHypothesis.LESS:
        low, r_low = -math.inf, -math.inf
    assert r.ci_diff == pytest.approx((low, high), rel=1e-12)
    assert r.ci_relative == pytest.approx((r_low - 1, r_high - 1), rel=1e-12)
    # Unpooled SE, reported as a description of the estimate.
    assert r.standard_error == pytest.approx(math.sqrt(0.01 * 0.99 / 5000 + 0.0048 * 0.9952 / 1250))


def test_run_synthesis_less_direction_with_a_small_challenger():
    # 1% against 0.56% with 5,000 : 1,250 visitors: the Wald z called this significant
    # ("less", p = 0.0414); the score test does not (p = 0.0662).
    data = ExperimentInput(visitors=[5000, 1250], conversions=[50, 7], alternative="less")
    r = run_synthesis(data)[0]
    assert not r.is_significant and r.p_value == pytest.approx(0.0662, abs=1e-4)
    assert r.ci_diff[1] > 0 and r.ci_relative[1] > 0


def test_run_synthesis_sidak_alpha_reaches_the_intervals():
    data = ExperimentInput(visitors=[4000, 4000, 4000, 4000], conversions=[200, 240, 210, 260])
    alpha = 1 - 0.95 ** (1 / 3)
    for r, x in zip(run_synthesis(data), (240, 210, 260)):
        low, high = score_interval_difference(x, 4000, 200, 4000, norm.ppf(1 - alpha / 2))
        assert r.ci_diff == pytest.approx((low, high), rel=1e-12)
        assert r.is_significant == (low > 0 or high < 0)


# Limits computed with 60-digit arithmetic (the restricted MLE from the cubic's root, Z from
# eq. (3), the root of Z = +-z searched with mpmath), roadmap C1.4. Very unequal arms: the
# cubic is solved for the smaller arm, and the search starts from the observed difference
# instead of evaluating Z within 1e-12 of -1 or 1, where it loses its digits (the first case
# returned -1 for its lower limit, the second was off by 1e-3 relative).
REFERENCE_LIMITS = [
    ((11, 861, 13, 13), 0, -0.993241810169985),
    ((0, 1, 361, 187329), 0, -0.00213351818605738),
    ((0, 1, 361, 187329), 1, 0.921121861580579),
    ((3, 3, 6, 5790), 1, 0.999575851175441),
    ((2, 2, 161, 1324), 1, 0.895186929483301),
]


@pytest.mark.parametrize("counts,side,limit", REFERENCE_LIMITS)
def test_limits_with_very_unequal_arms_match_a_60_digit_reference(counts, side, limit):
    x1, n1, x2, n2 = counts
    z = 1.959963984540054
    assert score_interval_difference(x1, n1, x2, n2, z)[side] == pytest.approx(limit, abs=1e-10)
    swapped = score_interval_difference(x2, n2, x1, n1, z)
    complement = score_interval_difference(n1 - x1, n1, n2 - x2, n2, z)
    for mirror in (swapped, complement):
        assert -mirror[1 - side] == pytest.approx(limit, abs=1e-10)


def test_a_limit_is_an_end_only_where_the_score_vanishes_there():
    # Lower limit -1 only for 0/n1 against n2/n2; upper limit 1 only for n1/n1 against 0/n2.
    assert score_interval_difference(0, 10, 10, 10, Z95)[0] == -1.0
    assert score_interval_difference(10, 10, 0, 10, Z95)[1] == 1.0
    assert score_interval_difference(1, 10, 10, 10, Z95)[0] > -1.0
    assert score_interval_difference(0, 10, 9, 10, Z95)[0] > -1.0
