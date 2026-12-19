"""
Properties of the continuous-metric engine (roadmap C1.4, docs/dev/design/property-tests.md
sections 3, 4.1 and 6).
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from _strategies import MIRROR, SCALE, assert_sane, close
from foe.continuous import ContinuousMetricEngine
from foe.continuous.lognormal import DRAWS, TEST_NAME as LOGNORMAL
from foe.core.models import RiskFlag
from foe.core.models.continuous import ContinuousMetricConfig
from foe.core.models.continuous_options import AnalysisUnit, ContinuousApproach

GROUP = "experience_variant_label"
FAMILIES = ["normal", "lognormal", "gamma", "per_visitor"]


def _values(family, rng, n, i):
    if family == "normal":
        return rng.normal(100.0 + 2.0 * i, 10.0, n)
    if family == "lognormal":
        return rng.lognormal(3.0 + 0.1 * i, 0.8, n)
    if family == "gamma":
        return rng.gamma(2.0, 25.0 + 3.0 * i, n)
    return np.where(rng.random(n) < 0.9, 0.0, rng.gamma(2.0, 40.0 + 4.0 * i, n))


@st.composite
def frames(draw, families=FAMILIES):
    """(family, frame) with 2 or 3 arms of 40-300 rows; arm "ctl" sorts first."""
    family = draw(st.sampled_from(families))
    k = draw(st.integers(2, 3))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    n = draw(st.integers(40, 300))
    names = ["ctl", "v1", "v2"][:k]
    values = np.concatenate([_values(family, rng, n, i) for i in range(k)])
    return family, pd.DataFrame({GROUP: np.repeat(names, n), "kpi": values})


def _config(family, **kw):
    unit = AnalysisUnit.PER_VISITOR if family == "per_visitor" else AnalysisUnit.PER_TRANSACTION
    return ContinuousMetricConfig(kpi="kpi", unit=unit, **kw)


def _run(df, config):
    return ContinuousMetricEngine().run_comparison_suite(df, config)


def _approaches(family):
    return [ContinuousApproach.HEURISTIC] + (
        [ContinuousApproach.GAMMA_GLM] if family != "normal" else [])


# --------------------------------------------------------------------- #
#  Scale and shift
# --------------------------------------------------------------------- #

def _monte_carlo_close(a, b):
    """Two p-values of the lognormal route from different draws: within 5 Monte Carlo
    standard errors of each other."""
    p = max(a, b)
    return abs(a - b) <= 5.0 * (2.0 * p * (1.0 - p) / DRAWS) ** 0.5 + 1e-12


@settings(max_examples=15)
@given(data=frames(), scale=st.sampled_from([1e-6, 1e-3, 7.3, 1e3, 1e6]))
def test_scaling_the_values_keeps_route_and_p(data, scale):
    """Every route is scale-free. The lognormal route draws from streams keyed by the arm's
    values (section 5), which scaling changes: its p-value holds within Monte Carlo error."""
    family, df = data
    for approach in _approaches(family):
        config = _config(family, approach=approach)
        a = _run(df, config)
        b = _run(df.assign(kpi=df["kpi"] * scale), config)
        assert a.test_name == b.test_name
        if a.test_name == LOGNORMAL:
            assert _monte_carlo_close(a.p_value, b.p_value), (a.p_value, b.p_value)
        else:
            assert close(a.p_value, b.p_value, rel=SCALE,
                         abs_tol=1e-12), (a.p_value, b.p_value)


# An offset of 1e12 is stored to about 1e-4; with a spread of 10 the p-value moves by about
# 2e-5 on any method (section 4.1).
SHIFTS = [(1e6, SCALE), (1e9, SCALE), (1e12, 1e-3)]


@settings(max_examples=8)
@pytest.mark.parametrize("shift,rel", SHIFTS)
@given(data=frames(families=["normal"]))
def test_normal_data_plus_a_constant_keeps_route_and_p(shift, rel, data):
    """Shift-free routes only. Normal data that fail the normality check by chance go to the
    lognormal check, and log(100 + x) and log(1e9 + x) differ in shape: the lognormal family has
    no shift symmetry, so such draws are skipped."""
    _, df = data
    config = _config("normal")
    a = _run(df, config)
    b = _run(df.assign(kpi=df["kpi"] + shift), config)
    assume(LOGNORMAL not in (a.test_name, b.test_name))
    assert a.test_name == b.test_name
    assert close(a.p_value, b.p_value, rel=rel, abs_tol=1e-12), (a.p_value, b.p_value)


# --------------------------------------------------------------------- #
#  Labels and row order
# --------------------------------------------------------------------- #

@settings(max_examples=10)
@given(data=frames(), seed=st.integers(0, 2**32 - 1))
def test_renamed_arms_and_shuffled_rows_keep_p(data, seed):
    family, df = data
    names = {"ctl": "Control 'A'", "v1": "b\u00e9ta", "v2": "c c"}
    moved = df.assign(**{GROUP: df[GROUP].map(names)}
                      ).sample(frac=1.0, random_state=seed)
    for approach in _approaches(family):
        a = _run(df, _config(family, approach=approach))
        b = _run(moved, _config(family, approach=approach))
        assert a.test_name == b.test_name
        # The lognormal route draws per arm from the arm's values (section 5).
        assert close(a.p_value, b.p_value, rel=MIRROR,
                     abs_tol=1e-12), (a.p_value, b.p_value)


# --------------------------------------------------------------------- #
#  Degenerate and extreme inputs (section 6)
# --------------------------------------------------------------------- #

def _frame(values_by_arm):
    rows = [(arm, v) for arm, values in values_by_arm.items() for v in values]
    return pd.DataFrame(rows, columns=[GROUP, "kpi"])


@pytest.mark.parametrize("unit", list(AnalysisUnit))
def test_values_around_1e200_raise_a_value_error(unit):
    df = _frame({"a": [1e200, 2e200, 3e200, 1.5e200],
                "b": [2e200, 4e200, 1e200, 3e200]})
    with pytest.raises(ValueError, match="larger unit"):
        _run(df, ContinuousMetricConfig(kpi="kpi", unit=unit))


@pytest.mark.parametrize("unit", list(AnalysisUnit))
def test_constant_data_give_p_one(unit):
    result = _run(_frame({"a": [5.0] * 30, "b": [5.0] * 30}),
                  ContinuousMetricConfig(kpi="kpi", unit=unit))
    assert result.p_value == 1.0
    assert RiskFlag.PRIMARY_TEST_FAILED in result.risk_flags
    assert_sane(result)


@pytest.mark.parametrize("approach", list(ContinuousApproach))
@pytest.mark.parametrize("values", [
    {"a": [5.0], "b": [7.0]},                                  # a single value an arm
    {"a": [0.0] * 30, "b": [0.0] * 30},                        # all zeros
    {"a": [0.0] * 29 + [3.0], "b": [0.0] * 30},                # one arm all zeros
    # constant within each arm
    {"a": [5.0] * 30, "b": [6.0] * 30},
])
def test_degenerate_per_visitor_data_give_a_result_or_a_value_error(approach, values):
    try:
        result = _run(_frame(values), ContinuousMetricConfig(
            kpi="kpi", unit=AnalysisUnit.PER_VISITOR, approach=approach))
    except ValueError:
        return
    assert_sane(result)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_extreme_scales_keep_the_route_and_p(scale):
    rng = np.random.default_rng(3)
    df = _frame({"a": rng.gamma(2.0, 25.0, 200), "b": rng.gamma(2.0, 28.0, 200)})
    for approach in ContinuousApproach:
        config = ContinuousMetricConfig(kpi="kpi", approach=approach)
        a, b = _run(df, config), _run(df.assign(kpi=df["kpi"] * scale), config)
        assert a.test_name == b.test_name
        assert close(a.p_value, b.p_value, rel=SCALE), (a.p_value, b.p_value)
