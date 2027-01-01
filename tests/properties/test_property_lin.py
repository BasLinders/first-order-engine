"""
Properties of Lin's adjustment (roadmap C1.4, docs/dev/design/property-tests.md sections 3,
4.1 and 6).
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from _strategies import MIRROR, SCALE, assert_sane, close
from foe.frequentist import FrequentistEngine

NAMES = ["control", "b", "c"]


@st.composite
def frames(draw, outcomes=("binary", "continuous")):
    """(outcome kind, frame) with columns variant, pre and y: 2 or 3 arms of 50-500 rows."""
    outcome = draw(st.sampled_from(outcomes))
    k = draw(st.integers(2, 3))
    n = draw(st.integers(50, 500))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    pre = rng.gamma(2.0, 10.0, k * n)
    arm = np.repeat(np.arange(k), n)
    signal = 0.02 * pre + 0.1 * arm + rng.normal(0.0, 1.0, k * n)
    if outcome == "binary":
        y = (signal > np.quantile(signal, 0.8)).astype(float)
    else:
        y = 50.0 + 3.0 * signal
    return outcome, pd.DataFrame({"variant": np.array(NAMES[:k])[arm], "pre": pre, "y": y})


def _run(df, **kw):
    return FrequentistEngine.run_lin_adjustment(df, "y", "pre", control_label="control", **kw)


def _same(a_rows, b_rows, rel, lift_scale=1.0):
    for a, b in zip(a_rows, b_rows):
        assert a.variant == b.variant
        assert close(a.p_value, b.p_value, rel=rel,
                     abs_tol=1e-12), (a.p_value, b.p_value)
        assert close(a.absolute_lift * lift_scale, b.absolute_lift, rel=rel, abs_tol=1e-12), \
            (a.absolute_lift, b.absolute_lift)


@given(data=frames(), a=st.sampled_from([-3.0, 1e-3, 2.5, 1e4]),
       b=st.sampled_from([0.0, -40.0, 1e6]))
def test_affine_covariate_keeps_lift_and_p(data, a, b):
    _, df = data
    _same(_run(df), _run(df.assign(pre=a * df["pre"] + b)), rel=SCALE)


@given(data=frames(outcomes=("continuous",)), c=st.sampled_from([1e-6, 0.3, 7.0, 1e6]))
def test_continuous_outcome_times_c_scales_the_lift(data, c):
    _, df = data
    _same(_run(df), _run(df.assign(y=df["y"] * c)), rel=SCALE, lift_scale=c)


# An offset of 1e12 is stored to about 1e-4 (section 4.1); Lin's p-value then moves by about
# 4e-5, the rounding floor of the shifted outcome.
SHIFTS = [(1e3, SCALE), (1e6, SCALE), (1e9, SCALE), (1e12, 1e-3)]


@settings(max_examples=10)
@pytest.mark.parametrize("shift,rel", SHIFTS)
@given(data=frames(outcomes=("continuous",)))
def test_continuous_outcome_plus_a_constant_keeps_lift_and_p(shift, rel, data):
    _, df = data
    _same(_run(df), _run(df.assign(y=df["y"] + shift)), rel=rel)


@settings(max_examples=10)
@pytest.mark.parametrize("shift,rel", SHIFTS)
@given(data=frames())
def test_covariate_plus_a_constant_keeps_lift_and_p(shift, rel, data):
    _, df = data
    _same(_run(df), _run(df.assign(pre=df["pre"] + shift)), rel=rel)


@given(data=frames(), seed=st.integers(0, 2**32 - 1))
def test_shuffled_rows_give_the_same_result(data, seed):
    _, df = data
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    a_rows, b_rows = _run(df), _run(shuffled)
    _same(a_rows, b_rows, rel=MIRROR)
    for a, b in zip(a_rows, b_rows):
        assert close(a.ci, b.ci, rel=MIRROR, abs_tol=1e-12)
        assert a.analysis_settings.input_hash == b.analysis_settings.input_hash


# --------------------------------------------------------------------- #
#  Degenerate and extreme inputs (section 6)
# --------------------------------------------------------------------- #

def _frame(y_control, y_challenger, pre=None):
    n0, n1 = len(y_control), len(y_challenger)
    pre = np.linspace(1.0, 9.0, n0 + n1) if pre is None else pre
    return pd.DataFrame({"variant": ["control"] * n0 + ["b"] * n1, "pre": pre,
                         "y": list(y_control) + list(y_challenger)})


def test_values_around_1e200_raise_a_value_error():
    df = _frame([1e200, 2e200, 3e200] * 5, [2e200, 1e200, 4e200] * 5)
    with pytest.raises(ValueError, match="larger unit"):
        _run(df)
    with pytest.raises(ValueError, match="larger unit"):
        _run(df.assign(y=np.arange(30.0), pre=df["y"]))


@pytest.mark.parametrize("y0,y1", [
    ([0.0] * 40, [0.0] * 40),            # binary 0% in both arms
    ([1.0] * 40, [1.0] * 40),            # 100% in both arms
    ([0.0] * 40, [1.0] * 40),            # 0% against 100%
    ([0.0] * 39 + [1.0], [1.0] * 40),
    ([5.0] * 40, [5.0] * 40),            # constant continuous values
    ([5.0] * 40, [7.0] * 40),            # constant within each arm
    ([3.0], [4.0]),                      # a single value an arm
])
def test_degenerate_outcomes_give_a_result_or_a_value_error(y0, y1):
    for pre in (None, np.full(len(y0) + len(y1), 2.0)):     # varying and constant covariate
        try:
            rows = _run(_frame(y0, y1, pre))
        except ValueError:
            continue
        for row in rows:
            if np.isnan(row.std_err):
                # Documented: an arm its own line fits exactly (two rows or fewer) has no
                # standard error; p and the interval are NaN and nothing is significant.
                assert np.isnan(row.p_value) and not row.is_significant
                assert all(np.isnan(v) for v in row.ci)
            else:
                assert_sane(row)
