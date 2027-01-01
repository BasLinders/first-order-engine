"""
Sample size from the tail of historical data (roadmap C1.12,
docs/dev/derivations/tail-sample-size.md) and the allocation option of the
continuous planner.
"""

import math

import numpy as np
import pytest
from scipy.stats import norm, skew

from foe.core.models import AlternativeHypothesis, AnalysisUnit, Correction
from foe.pretest import PretestEngine as Engine
from foe.pretest.core import get_z_alpha

TWO_SIDED = AlternativeHypothesis.TWO_SIDED
LN1_SKEW = (math.e + 2) * math.sqrt(math.e - 1)  # lognormal, log standard deviation 1


def _gong_a1(gx, sx, gy, sy, k, z):
    """a1 of Gong et al. (2025), Theorem 3, written out from the theorem."""
    return ((2 * z**2 + 1) * norm.pdf(z) / 6 * math.sqrt((1 + k) / k)
            * (gy * sy**3 - k**2 * gx * sx**3) / (k * sx**2 + sy**2) ** 1.5)


def _control_need(gamma, k, z, eps):
    """Unrounded control size from the general a1 with both arms alike."""
    return (_gong_a1(gamma, 1.0, gamma, 1.0, k, z) / eps) ** 2 / (1 + k)


# --------------------------------------------------------------------- #
#  The size
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("gamma", [0.5, 2.0, LN1_SKEW, -3.0])
@pytest.mark.parametrize("k", [0.1, 0.25, 2.0, 4.0, 9.0])
@pytest.mark.parametrize("tolerance", [0.2, 0.4])
def test_size_is_the_general_first_order_size(gamma, k, tolerance):
    """The closed form with one distribution in both arms (note §3.3) equals
    Theorem 3's a1 with gamma_x = gamma_y and sigma_x = sigma_y, any sigma."""
    z = norm.ppf(0.975)
    r = Engine.calculate_tail_sample_size(
        2, k, skewness=gamma, tail_tolerance=tolerance)
    need = _control_need(gamma, k, z, tolerance * 0.025)
    assert r["n_control"] == math.ceil(need)
    assert r["n_per_challenger"] == [math.ceil(round(k * r["n_control"], 9))]
    assert r["total_n"] == r["n_control"] + r["n_per_challenger"][0]
    # sigma cancels
    a_scaled = _gong_a1(gamma, 7.0, gamma, 7.0, k, z)
    assert a_scaled == pytest.approx(_gong_a1(gamma, 1.0, gamma, 1.0, k, z), rel=1e-12)


def test_gong_lognormal_example_from_the_formula():
    """LN(0, 1), k = 5, eps = 0.01: N_min(1) = 8,757 from the formula (note §5.1;
    the paper prints 8,712)."""
    r = Engine.calculate_tail_sample_size(2, 5, skewness=LN1_SKEW, tail_tolerance=0.4)
    need = 6 * _control_need(LN1_SKEW, 5, norm.ppf(0.975), 0.01)
    assert need == pytest.approx(8756.63, abs=0.01)
    assert r["total_n"] >= need


@pytest.mark.parametrize("k", [2.0, 4.0, 9.0])
def test_a_split_and_its_mirror_need_the_same_total(k):
    a = Engine.calculate_tail_sample_size(2, k, skewness=4.0)
    b = Engine.calculate_tail_sample_size(2, 1 / k, skewness=4.0)
    z = norm.ppf(0.975)
    exact = _control_need(4.0, k, z, 0.005) * (1 + k)
    assert _control_need(4.0, 1 / k, z, 0.005) * \
                         (1 + 1 / k) == pytest.approx(exact, rel=1e-12)
    assert abs(a["total_n"] - b["total_n"]) <= math.ceil(k) + 1


def test_equal_arms_need_no_tail_size():
    r = Engine.calculate_tail_sample_size(3, 1, skewness=20.0)
    assert r["n_control"] == 0 and r["n_per_challenger"] == [0, 0] and r["total_n"] == 0
    assert "equal arms" in r["conclusion"]


def test_zero_skewness_needs_no_tail_size():
    r = Engine.calculate_tail_sample_size(2, 4, skewness=0.0)
    assert r["total_n"] == 0
    assert "skewness of 0" in r["conclusion"]


def test_a_large_split_tends_to_the_one_sample_size():
    """As k grows the control size tends to (c(z) gamma / eps)^2 (note §3.4); at
    eps = 0.0045 on a 0.025 tail that is Kohavi et al.'s 355 gamma^2."""
    z = norm.ppf(0.975)
    c = (2 * z**2 + 1) * norm.pdf(z) / 6
    tolerance = c / math.sqrt(355) / 0.025
    r = Engine.calculate_tail_sample_size(
        2, 1e4, skewness=2.0, tail_tolerance=tolerance)
    assert r["n_control"] == pytest.approx(355 * 4, rel=1e-3)


def test_one_sided_uses_the_one_sided_critical_value_either_way():
    z = norm.ppf(0.95)
    need = _control_need(3.0, 4, z, 0.2 * 0.05)
    for alt in (AlternativeHypothesis.GREATER, AlternativeHypothesis.LESS):
        r = Engine.calculate_tail_sample_size(2, 4, skewness=3.0, alternative=alt)
        assert r["n_control"] == math.ceil(need)
        assert r["nominal_tail"] == pytest.approx(0.05)
    # the sign of the skewness does not matter
    assert (Engine.calculate_tail_sample_size(2, 4, skewness=-3.0)["n_control"]
            == Engine.calculate_tail_sample_size(2, 4, skewness=3.0)["n_control"])


def test_several_challengers_take_the_largest_control_size():
    ratios = [0.5, 2.0, 4.0]
    # Continuous metrics plan at the continuous engine's Bonferroni level (C2.1).
    z = get_z_alpha(4, 0.05, TWO_SIDED, correction=Correction.BONFERRONI)
    eps = 0.2 * norm.sf(z)
    r = Engine.calculate_tail_sample_size(4, ratios, skewness=3.0)
    need = max(_control_need(3.0, k, z, eps) for k in ratios)
    assert r["n_control"] == math.ceil(need)
    assert r["n_per_challenger"] == [
        math.ceil(round(k * r["n_control"], 9)) for k in ratios]
    assert r["nominal_tail"] == pytest.approx(norm.sf(z))
    # one ratio for every challenger
    same = Engine.calculate_tail_sample_size(4, 4.0, skewness=3.0)
    assert same["allocation"] == [4.0, 4.0, 4.0]


def test_size_falls_as_the_tolerance_widens():
    sizes = [Engine.calculate_tail_sample_size(2, 4, skewness=5.0, tail_tolerance=t)["total_n"]
             for t in (0.1, 0.2, 0.4, 0.8)]
    assert sizes == sorted(sizes, reverse=True)


# --------------------------------------------------------------------- #
#  Skewness from a history
# --------------------------------------------------------------------- #


def test_sample_skewness_is_the_moment_estimate():
    rng = np.random.default_rng(12)
    x = rng.gamma(0.5, 3.0, 5_000)
    assert Engine.sample_skewness(x) == pytest.approx(skew(x, bias=True), rel=1e-12)
    # shift and scale free, large offset included
    assert Engine.sample_skewness(
        1e9 + 3 * x) == pytest.approx(skew(x, bias=True), rel=1e-6)


def test_history_and_its_skewness_give_the_same_size():
    rng = np.random.default_rng(5)
    x = np.where(rng.random(20_000) < 0.05, rng.lognormal(3, 1, 20_000), 0.0)
    g = Engine.sample_skewness(x)
    a = Engine.calculate_tail_sample_size(
        2, 4, history=x, unit=AnalysisUnit.PER_VISITOR)
    b = Engine.calculate_tail_sample_size(
        2, 4, skewness=g, unit=AnalysisUnit.PER_VISITOR)
    assert a["n_control"] == b["n_control"]
    assert a["skewness_source"] == "history" and b["skewness_source"] == "supplied"
    assert b["growth_ratio"] is None
    assert a["growth_ratio"] == pytest.approx(
        (g / Engine.sample_skewness(x[:2_000])) ** 2, rel=1e-12)
    assert "20,000 historical values" in a["conclusion"]
    assert "lower bound" in a["conclusion"]


def test_growth_ratio_is_none_without_a_usable_first_tenth():
    x = np.r_[np.zeros(10), np.arange(1.0, 91.0)]  # first tenth all zero
    assert Engine.skewness_growth_ratio(x) is None
    r = Engine.calculate_tail_sample_size(2, 4, history=x)
    assert r["growth_ratio"] is None and r["n_control"] >= 0


@pytest.mark.parametrize("history", [
    [1.0, 2.0],
    [1.0, 1.0, 2.0, 2.0],
    [[1.0, 2.0, 3.0]],
    [1.0, 2.0, np.nan, 4.0],
    [1.0, 2.0, np.inf, 4.0],
])
def test_unusable_histories_are_invalid(history):
    with pytest.raises(ValueError):
        Engine.sample_skewness(history)
    r = Engine.calculate_tail_sample_size(2, 4, history=history)
    assert r["n_control"] is None and r["conclusion"].startswith("Invalid inputs")


# --------------------------------------------------------------------- #
#  Power plan and invalid inputs
# --------------------------------------------------------------------- #


def test_power_plan_names_the_binding_requirement():
    plan = Engine.calculate_fixed_sample_size_continuous(10, 100, 0.05, 2, allocation=4)
    tail = Engine.calculate_tail_sample_size(2, 4, skewness=20.0, power_plan=plan)
    assert tail["n_control"] > plan["n_control"]
    assert tail["binding"] == "tail" and tail["n_control_planned"] == tail["n_control"]
    assert "tail requirement binds" in tail["conclusion"]

    mild = Engine.calculate_tail_sample_size(2, 4, skewness=1.0, power_plan=plan)
    assert mild["binding"] == "power" and mild["n_control_planned"] == plan["n_control"]
    assert mild["n_per_challenger_planned"] == plan["n_per_challenger"]
    assert mild["total_n_planned"] == plan["total_n"]


def test_power_plan_with_another_allocation_is_invalid():
    plan = Engine.calculate_fixed_sample_size_continuous(10, 100, 0.05, 2, allocation=2)
    r = Engine.calculate_tail_sample_size(2, 4, skewness=3.0, power_plan=plan)
    assert r["n_control"] is None and "power_plan" in r["conclusion"]


@pytest.mark.parametrize("kwargs", [
    dict(skewness=None),
    dict(skewness=2.0, history=[1.0, 2.0, 5.0]),
    dict(skewness=float("nan")),
    dict(skewness="a"),
    dict(skewness=2.0, tail_tolerance=0.0),
    dict(skewness=2.0, tail_tolerance=1.0),
    dict(skewness=2.0, alpha=0.0),
    dict(skewness=2.0, allocation=0.0),
    dict(skewness=2.0, allocation=[2.0, 3.0]),
    dict(skewness=2.0, allocation=float("inf")),
    dict(skewness=2.0, num_variants=1),
])
def test_invalid_inputs(kwargs):
    args = dict(num_variants=2, allocation=4.0)
    args.update(kwargs)
    r = Engine.calculate_tail_sample_size(**args)
    assert r["n_control"] is None and r["total_n"] is None
    assert r["conclusion"].startswith("Invalid inputs")


# --------------------------------------------------------------------- #
#  Allocation in the continuous planner
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("num_variants", [2, 3, 4])
def test_default_allocation_keeps_the_equal_arm_result(num_variants):
    base = Engine.calculate_fixed_sample_size_continuous(
        25.0, 900.0, 0.03, num_variants)
    listed = Engine.calculate_fixed_sample_size_continuous(
        25.0, 900.0, 0.03, num_variants, allocation=[1.0] * (num_variants - 1))
    assert listed == base
    assert base["n_per_challenger"] == [base["n_per_variant"]] * (num_variants - 1)
    assert base["total_n"] == base["n_per_variant"] * num_variants
    assert "per variant" in base["conclusion"]


@pytest.mark.parametrize("ratios", [[4.0], [0.25], [0.5, 2.0], [1.0, 3.0, 9.0]])
def test_unequal_allocation_reaches_the_target_power(ratios):
    mean, variance, mde = 25.0, 900.0, 0.05
    nv = len(ratios) + 1
    r = Engine.calculate_fixed_sample_size_continuous(
        mean, variance, mde, nv, allocation=ratios)
    z = get_z_alpha(nv, 0.05, TWO_SIDED, correction=Correction.BONFERRONI)
    delta = mean * mde
    for k, n_y in zip(ratios, r["n_per_challenger"]):
        se = math.sqrt(variance / r["n_control"] + variance / n_y)
        assert norm.cdf(delta / se - z) >= 0.8 - 1e-12
    # the control is the smallest that reaches it for the worst challenger
    worst = max(variance + variance / k for k in ratios)
    assert r["n_control"] == math.ceil((z + norm.ppf(0.8)) ** 2 * worst / delta**2)
    assert r["total_n"] == r["n_control"] + sum(r["n_per_challenger"])
    assert "in the control" in r["conclusion"]


def test_challenger_sizes_ignore_floating_point_noise():
    r = Engine.calculate_fixed_sample_size_continuous(1.0, 1.0, 0.5, 2, allocation=0.3)
    assert r["n_per_challenger"][0] == math.ceil(round(0.3 * r["n_control"], 9))


@pytest.mark.parametrize("allocation", [0.0, -1.0, float("nan"), [1.0, 2.0], "x"])
def test_invalid_allocation(allocation):
    r = Engine.calculate_fixed_sample_size_continuous(
        25.0, 900.0, 0.03, 2, allocation=allocation)
    assert r["n_per_variant"] == 0 and r["conclusion"].startswith("Invalid inputs")
