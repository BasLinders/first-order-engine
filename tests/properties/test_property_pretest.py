"""
Properties of the pre-test planners (roadmap C1.4, docs/dev/design/property-tests.md
sections 3 and 6).
"""

import math

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from foe.core.models import AlternativeHypothesis
from foe.pretest import mde as M
from foe.pretest import power as P
from foe.pretest import sample_size as S

baselines = st.floats(0.001, 0.6)
mdes = st.floats(0.01, 0.5)
alphas = st.floats(0.001, 0.2)
powers = st.floats(0.5, 0.99)
variants = st.integers(2, 4)
alternatives = st.sampled_from(list(AlternativeHypothesis))


def _n(baseline, mde, k=2, alpha=0.05, power=0.8, alt=AlternativeHypothesis.TWO_SIDED):
    return S.calculate_fixed_sample_size(baseline, mde, k, alpha, power, alt)["n_per_variant"]


@given(b=baselines, m1=mdes, m2=mdes, k=variants, alt=alternatives)
def test_sample_size_does_not_fall_as_the_mde_falls(b, m1, m2, k, alt):
    small, large = sorted((m1, m2))
    assert _n(b, small, k, alt=alt) >= _n(b, large, k, alt=alt)


@given(b=baselines, m=mdes, p1=powers, p2=powers, a1=alphas, a2=alphas, k=variants)
def test_sample_size_rises_with_power_and_as_alpha_falls(b, m, p1, p2, a1, a2, k):
    lo_p, hi_p = sorted((p1, p2))
    lo_a, hi_a = sorted((a1, a2))
    assert _n(b, m, k, power=hi_p) >= _n(b, m, k, power=lo_p)
    assert _n(b, m, k, alpha=lo_a) >= _n(b, m, k, alpha=hi_a)


@given(b=baselines, m=mdes, n1=st.integers(10, 10**6), n2=st.integers(10, 10**6), k=variants,
       alt=alternatives)
def test_power_does_not_fall_as_n_rises(b, m, n1, n2, k, alt):
    lo, hi = sorted((n1, n2))
    power = [P.calculate_power_binomial(b, m, n, k, alternative=alt)[
                                        "power"] for n in (lo, hi)]
    assert power[1] >= power[0] - 1e-12


@given(b=baselines, m=mdes, k=variants, power=powers, alpha=alphas, alt=alternatives)
def test_power_at_the_planned_n_reaches_the_target(b, m, k, power, alpha, alt):
    n = _n(b, m, k, alpha, power, alt)
    reached = P.calculate_power_binomial(b, m, n, k, alpha, power, alt)["power"]
    # Two-sided power also counts the far tail, so it can exceed the one-sided target.
    assert reached >= power - 1e-9, (n, reached, power)


@given(visitors=st.integers(1_000, 10**7), rate=st.floats(0.005, 0.5), k=variants,
       risk=st.sampled_from([80.0, 90.0, 95.0, 99.0]), trust=st.sampled_from([70.0, 80.0, 90.0]))
def test_the_mde_table_and_the_sample_size_invert_each_other(visitors, rate, k, risk, trust):
    conversions = int(visitors * rate)
    assume(conversions > 0)
    table = M.calculate_mde_table(k, visitors, conversions, risk, trust)["table"]
    baseline = conversions / visitors
    for row in table:
        mde = row["MDE"] / 100
        assume(baseline * (1 + mde) <= 1)
        n = _n(baseline, mde, k, alpha=1 - risk / 100, power=trust / 100)
        # The table's n is exact; the sample size rounds its real-valued n up.
        assert row["Visitors_Per_Variant"] <= n <= row["Visitors_Per_Variant"] + \
            1, (row, n)


@given(mean=st.floats(1.0, 500.0), cv=st.floats(0.2, 3.0), m=mdes,
       c=st.sampled_from([1e-6, 0.01, 7.0, 1e6]), k=variants)
def test_continuous_planner_is_free_of_the_unit(mean, cv, m, c, k):
    """Mean and standard deviation times c, the same relative MDE: the same n."""
    sd = cv * mean
    a = S.calculate_fixed_sample_size_continuous(mean, sd**2, m, k)["n_per_variant"]
    b = S.calculate_fixed_sample_size_continuous(
        mean * c, (sd * c) ** 2, m, k)["n_per_variant"]
    # n is rounded up: an exact n may tip
    assert abs(a - b) <= max(1, 1e-9 * a), (a, b)


# --------------------------------------------------------------------- #
#  Degenerate and extreme inputs (section 6)
# --------------------------------------------------------------------- #

def _defined(result, key):
    value = result[key]
    assert isinstance(value, (int, float)) and not math.isnan(
        value) and value >= 0, result
    return value


@pytest.mark.parametrize("baseline,mde,alpha,power", [
    (1e-9, 0.1, 0.05, 0.8),         # baseline near 0
    (0.999, 0.001, 0.05, 0.8),      # baseline near 1
    (0.999, 0.01, 0.05, 0.8),       # target rate above 1
    (1.0, 0.1, 0.05, 0.8),
    (0.6, 1.0, 0.05, 0.8),          # target rate above 1
    (0.5, 1.0, 0.05, 0.8),          # target rate exactly 1
    (0.05, 1e-9, 0.05, 0.8),        # MDE near 0
    (0.05, 0.1, 0.05, 0.999999),    # power near 1
    (0.05, 0.1, 1e-12, 0.8),        # alpha near 0
    (0.05, 0.1, 0.05, 1.0),         # power 1: no finite n
    (0.05, 0.1, 0.05, 0.0),
    (0.05, 0.1, 0.0, 0.8),
])
def test_extreme_planning_inputs_give_a_defined_n(baseline, mde, alpha, power):
    result = S.calculate_fixed_sample_size(baseline, mde, 2, alpha, power)
    n = _defined(result, "n_per_variant")
    if baseline * (1 + mde) > 1 or not (0 < alpha < 1 and 0 < power < 1):
        assert n == 0 and "Invalid" in result["conclusion"]
    continuous = S.calculate_fixed_sample_size_continuous(
        50.0, 400.0, mde, 2, alpha, power)
    _defined(continuous, "n_per_variant")
    _defined(P.calculate_power_binomial(baseline, mde, 1000, 2, alpha), "power")
