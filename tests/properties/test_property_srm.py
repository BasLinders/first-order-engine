"""
Properties of the SRM check (roadmap C1.4, docs/dev/design/property-tests.md sections 3 and 6).
"""

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from _strategies import assert_fields, assert_sane, close
from foe.srm import SRMEngine

# The chi-square statistic is a sum over arms: in another order it can round differently.
SUM = 1e-12


@st.composite
def split(draw, min_arms=2, max_arms=5):
    """(observed visitors, expected weights) of one SRM check."""
    k = draw(st.integers(min_arms, max_arms))
    weights = [draw(st.sampled_from([1.0, 1.0, 2.0, 0.5, 3.0])) for _ in range(k)]
    total = draw(st.integers(10, 10**7))
    observed = [draw(st.integers(max(0, int(total * w / sum(weights) * 0.95)),
                                 int(total * w / sum(weights) * 1.05) + 1)) for w in weights]
    return observed, weights


@given(data=split(), order=st.randoms(use_true_random=False))
def test_permuting_arms_with_their_weights_keeps_p(data, order):
    observed, weights = data
    perm = order.sample(range(len(observed)), len(observed))
    a = SRMEngine.calculate_chi_squared(observed, weights)
    b = SRMEngine.calculate_chi_squared(
        [observed[i] for i in perm], [weights[i] for i in perm])
    assert close(a.p_value, b.p_value, rel=SUM), (a.p_value, b.p_value)
    assert a.is_mismatch == b.is_mismatch or close(a.p_value, 0.01, rel=1e-9)
    if perm[0] == 0:
        assert a.severity == b.severity


@given(data=split(), scale=st.sampled_from([1e-6, 0.25, 3.0, 7.0, 1e6]))
def test_scaling_the_weights_keeps_the_check(data, scale):
    observed, weights = data
    a = SRMEngine.calculate_chi_squared(observed, weights)
    b = SRMEngine.calculate_chi_squared(observed, [w * scale for w in weights])
    assert_fields(a, b, ["p_value", "severity", "is_mismatch"], rel=SUM)


# --------------------------------------------------------------------- #
#  diagnose_segments
# --------------------------------------------------------------------- #

@st.composite
def segmented(draw):
    """Rows of (variant, device, country), a few hundred visitors."""
    rows = draw(st.integers(40, 400))
    variant = ["A", "B"] + draw(st.lists(st.sampled_from(["A", "B"]), min_size=rows - 2,
                                         max_size=rows - 2))
    device = draw(st.lists(st.sampled_from(["mobile", "desktop", "tablet"]), min_size=rows,
                           max_size=rows))
    country = draw(st.lists(st.sampled_from(["NL", "DE", "FR", "US"]), min_size=rows,
                            max_size=rows))
    return pd.DataFrame({"variant": variant, "device": device, "country": country})


ROW_FIELDS = ["total_segment_visitors", "p_value", "severity", "status", "risk_flags"]


def _diagnose(df):
    rows = SRMEngine().diagnose_segments(
        df, ["device", "country"], "variant", [1.0, 1.0])
    return {(r.dimension, r.segment): r for r in rows}


@given(df=segmented(), seed=st.integers(0, 2**32 - 1))
def test_shuffled_rows_give_the_same_row_per_segment(df, seed):
    a = _diagnose(df)
    b = _diagnose(df.sample(frac=1.0, random_state=seed).reset_index(drop=True))
    assert a.keys() == b.keys()
    for key in a:
        assert_fields(a[key], b[key], ROW_FIELDS, rel=0.0, abs_tol=0.0)
    assert {r.analysis_settings.input_hash for r in a.values()} == \
        {r.analysis_settings.input_hash for r in b.values()}


@given(df=segmented())
def test_renamed_segments_give_the_same_rows(df):
    names = {"mobile": "Mobiel 'app'",
        "desktop": "bureau d\u00e9sktop", "tablet": "t a b"}
    a = _diagnose(df)
    b = _diagnose(df.assign(device=df["device"].map(names)))
    for (dim, seg), row in a.items():
        other = b[(dim, names.get(seg, seg) if dim == "device" else seg)]
        assert_fields(row, other, ROW_FIELDS, rel=0.0, abs_tol=0.0)


# --------------------------------------------------------------------- #
#  Degenerate and extreme inputs (section 6)
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("observed", [
    [1, 1], [1, 2], [2, 0], [0, 0], [10**12, 10**12 + 10**6], [10**15, 10**15], [2, 10**12],
])
def test_extreme_counts_give_a_sane_check(observed):
    result = SRMEngine.calculate_chi_squared(observed, [1.0, 1.0])
    assert_sane(result)
    assert -1.0 <= result.severity <= 1.0
