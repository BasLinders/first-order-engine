"""
Properties of foe.frequentist's power and risk functions (roadmap C1.4,
docs/dev/design/property-tests.md sections 3 and 6).
"""

import math

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from foe.core.models import AlternativeHypothesis
from foe.frequentist.power import calculate_analytical_power, run_vectorized_bootstrap_power
from foe.frequentist.risk import false_negative_discovery_rate, false_positive_risk

rates = st.floats(0.01, 0.6)
mdes = st.floats(0.01, 0.5)
alphas = st.floats(0.001, 0.2)
powers = st.floats(0.05, 0.99)
priors = st.floats(0.0, 1.0)
alternatives = st.sampled_from(list(AlternativeHypothesis))


def _power(b, n, m, alpha=0.05, alt=AlternativeHypothesis.TWO_SIDED):
    return calculate_analytical_power(b, n, n, m, alpha, alt)


def _fits(b, m, alt):
    p = b * (1 - m) if alt == AlternativeHypothesis.LESS else b * (1 + m)
    return 0 < p < 1


@given(b=rates, m=mdes, n1=st.integers(10, 10**6), n2=st.integers(10, 10**6), alt=alternatives)
def test_analytical_power_does_not_fall_as_n_rises(b, m, n1, n2, alt):
    assume(_fits(b, m, alt))
    lo, hi = sorted((n1, n2))
    assert _power(b, hi, m, alt=alt) >= _power(b, lo, m, alt=alt) - 1e-12


@given(b=rates, m1=mdes, m2=mdes, n=st.integers(10, 10**6), alt=alternatives)
def test_analytical_power_does_not_fall_as_the_effect_grows(b, m1, m2, n, alt):
    small, large = sorted((m1, m2))
    assume(_fits(b, large, alt))
    assert _power(b, n, large, alt=alt) >= _power(b, n, small, alt=alt) - 1e-12


@settings(max_examples=8)
@given(b=st.floats(0.05, 0.5), n=st.integers(2_000, 20_000), m=st.floats(0.02, 0.2),
       seed=st.integers(0, 2**31))
def test_bootstrap_power_is_within_monte_carlo_error_of_the_analytical(b, n, m, seed):
    assume(_fits(b, m, AlternativeHypothesis.TWO_SIDED))
    analytical = _power(b, n, m)
    draws = 4_000
    simulated = run_vectorized_bootstrap_power(
        b, n, n, m, n_bootstraps=draws, random_state=seed)
    # Monte Carlo error, plus the normal approximation's own error at these sizes.
    tolerance = 5 * math.sqrt(analytical * (1 - analytical) / draws) + 0.02
    assert abs(simulated - analytical) <= tolerance, (simulated, analytical)


@given(a1=alphas, a2=alphas, p1=powers, p2=powers, q1=priors, q2=priors)
def test_risks_are_probabilities_and_monotone(a1, a2, p1, p2, q1, q2):
    lo_a, hi_a = sorted((a1, a2))
    lo_p, hi_p = sorted((p1, p2))
    lo_q, hi_q = sorted((q1, q2))
    for f in (false_positive_risk, false_negative_discovery_rate):
        for args in ((lo_a, lo_p, lo_q), (hi_a, hi_p, hi_q)):
            assert 0.0 <= f(*args) <= 1.0
    eps = 1e-12
    # FPR = alpha P(H0) / (alpha P(H0) + power P(H1)): up with alpha, down with power and prior.
    assert false_positive_risk(
        hi_a, lo_p, lo_q) >= false_positive_risk(lo_a, lo_p, lo_q) - eps
    assert false_positive_risk(
        lo_a, hi_p, lo_q) <= false_positive_risk(lo_a, lo_p, lo_q) + eps
    assert false_positive_risk(
        lo_a, lo_p, hi_q) <= false_positive_risk(lo_a, lo_p, lo_q) + eps
    # FNDR = beta P(H1) / (beta P(H1) + (1 - alpha) P(H0)): up with alpha and prior, down with
    # power.
    fndr = false_negative_discovery_rate
    assert fndr(hi_a, lo_p, lo_q) >= fndr(lo_a, lo_p, lo_q) - eps
    assert fndr(lo_a, hi_p, lo_q) <= fndr(lo_a, lo_p, lo_q) + eps
    assert fndr(lo_a, lo_p, hi_q) >= fndr(lo_a, lo_p, lo_q) - eps


# --------------------------------------------------------------------- #
#  Degenerate and extreme inputs (section 6)
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("b,m,alpha", [
    (1e-9, 0.1, 0.05),      # baseline near 0
    (0.999, 0.0005, 0.05),  # baseline near 1
    (0.05, 1e-12, 0.05),    # MDE near 0
    (0.05, 0.1, 1e-12),     # alpha near 0
    (1.0, 0.1, 0.05),       # outside (0, 1): ValueError
    (0.6, 1.0, 0.05),
    (0.05, 0.0, 0.05),
])
def test_extreme_power_inputs_give_a_power_or_a_value_error(b, m, alpha):
    for f in (lambda: calculate_analytical_power(b, 1000, 1000, m, alpha),
              lambda: run_vectorized_bootstrap_power(b, 1000, 1000, m, alpha,
                                                     n_bootstraps=500, random_state=1)):
        try:
            power = f()
        except ValueError:
            continue
        assert 0.0 <= power <= 1.0


@pytest.mark.parametrize("alpha,power,prior", [
    (1e-12, 0.8, 0.5), (0.05, 1 - 1e-12, 0.5), (0.05, 0.8, 0.0), (0.05, 0.8, 1.0),
])
def test_extreme_risk_inputs_give_probabilities(alpha, power, prior):
    for f in (false_positive_risk, false_negative_discovery_rate):
        assert 0.0 <= f(alpha, power, prior) <= 1.0


@pytest.mark.parametrize("alpha,power", [(0.0, 0.8), (1.0, 0.8), (0.05, 0.0), (0.05, 1.0)])
def test_risk_levels_outside_the_open_unit_raise(alpha, power):
    for f in (false_positive_risk, false_negative_discovery_rate):
        with pytest.raises(ValueError):
            f(alpha, power, 0.5)
