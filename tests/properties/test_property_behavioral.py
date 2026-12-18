"""
Properties of BehavioralEngine.run_welch_inference (roadmap C1.4,
docs/dev/design/property-tests.md sections 3 and 6).
"""

import json

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from _strategies import MIRROR, close
from foe.behavioral import BehavioralEngine

GROUP = "experience_variant_label"
ENGINE = BehavioralEngine()


@st.composite
def frames(draw):
    """Two arms, "control" and "treat", of 2-400 values each."""
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    n0, n1 = draw(st.integers(2, 400)), draw(st.integers(2, 400))
    values = np.concatenate([rng.gamma(2.0, 30.0, n0), rng.gamma(2.0, 32.0, n1)])
    return pd.DataFrame({GROUP: ["control"] * n0 + ["treat"] * n1, "kpi": values})


def _run(df):
    return ENGINE.run_welch_inference(df, "kpi", "control")


@given(df=frames(), scale=st.sampled_from([1e-6, 0.3, 7.0, 1e6]))
def test_kpi_times_c_keeps_p_and_lift_and_scales_the_means(df, scale):
    """The lift is relative, so it stays; the arms' means scale with the KPI."""
    a, b = _run(df), _run(df.assign(kpi=df["kpi"] * scale))
    assert close(a["p_value"], b["p_value"], rel=MIRROR, abs_tol=1e-12)
    assert close(a["lift"], b["lift"], rel=MIRROR, abs_tol=1e-12)
    for group in ("group_control", "group_challenger"):
        assert close(a[group]["mean"] * scale, b[group]["mean"], rel=MIRROR)


@given(df=frames(), seed=st.integers(0, 2**32 - 1))
def test_shuffled_rows_and_a_renamed_challenger_keep_the_result(df, seed):
    moved = df.assign(**{GROUP: df[GROUP].replace("treat", "D\u00e9fi 'b'")})
    moved = moved.sample(frac=1.0, random_state=seed)
    a, b = _run(df), _run(moved)
    assert b["group_challenger"]["label"] == "D\u00e9fi 'b'"
    for key in ("p_value", "lift"):
        assert close(a[key], b[key], rel=MIRROR, abs_tol=1e-12), key


# The t-test warns of cancellation on values near 1e12; the case checks the result stays defined.
@pytest.mark.filterwarnings("ignore:Precision loss occurred:RuntimeWarning")
@pytest.mark.parametrize("control,challenger", [
    ([5.0] * 10, [5.0] * 10),       # constant, equal
    ([5.0] * 10, [6.0] * 10),       # constant within each arm
    ([0.0] * 10, [0.0] * 9 + [1.0]),
    ([1.0], [2.0, 3.0]),            # a single value in an arm
    ([1e12 + v for v in range(10)], [1e12 + v for v in range(1, 11)]),
])
def test_degenerate_data_give_a_json_safe_result_or_an_error(control, challenger):
    df = pd.DataFrame({GROUP: ["control"] * len(control) + ["treat"] * len(challenger),
                       "kpi": control + challenger})
    result = _run(df)
    json.dumps(result, allow_nan=False)
    if "error" not in result:
        assert 0.0 <= result["p_value"] <= 1.0
