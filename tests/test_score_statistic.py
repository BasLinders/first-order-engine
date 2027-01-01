"""
Skewness-corrected score statistic (roadmap item C1.9,
docs/dev/derivations/two-proportion-skewness.md): worked cases, edge cases, and its use as the
group-sequential test statistic.
"""

import math

import numpy as np
import pandas as pd
import pytest

from foe.core.models import AlternativeHypothesis
from foe.core.models.flags import RiskFlag
from foe.sequential import GSDEngine
from foe.sequential import TestType as SeqTestType
from foe.stats.score import corrected_score, one_sample_score_z, two_sample_score_z


def _pooled_z(x1, n1, x2, n2):
    p = (x1 + x2) / (n1 + n2)
    return (x1 / n1 - x2 / n2) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))


# Worked cases of the derivation note, section 5.
@pytest.mark.parametrize("x1,n1,x2,n2,expected", [
    (8, 70, 14, 280, 1.861178),
    (35, 1400, 112, 5600, 1.160036),
    (50, 1000, 50, 1000, 0.0),
])
def test_two_sample_worked_cases(x1, n1, x2, n2, expected):
    assert float(two_sample_score_z(x1, n1, x2, n2)
                 ) == pytest.approx(expected, abs=1e-6)


def test_one_sample_worked_case():
    assert float(one_sample_score_z(6, 200, 0.01)) == pytest.approx(2.329083, abs=1e-6)


def test_equal_arms_give_the_pooled_z_with_the_variance_factor():
    # mu3 = 0, so only N / (N - 1) remains (Laud 2017, Appendix A.1).
    z = float(two_sample_score_z(60, 1000, 45, 1000))
    assert z == pytest.approx(_pooled_z(60, 1000, 45, 1000) * \
                              math.sqrt(1999 / 2000), rel=1e-12)


def test_one_sample_at_half_is_uncorrected():
    assert float(one_sample_score_z(60, 100, 0.5)) == pytest.approx(2.0, rel=1e-12)


def test_swapping_arms_flips_the_sign():
    a = two_sample_score_z(8, 70, 14, 280)
    b = two_sample_score_z(14, 280, 8, 70)
    assert float(a) == pytest.approx(-float(b), rel=1e-12)


def test_correction_shrinks_the_skewed_tail():
    # Small challenger arm, low rate: the positive tail is the heavy one.
    corrected = float(two_sample_score_z(8, 70, 14, 280))
    assert 0 < corrected < _pooled_z(8, 70, 14, 280)
    corrected = float(two_sample_score_z(0, 70, 22, 280))
    assert corrected < 0 and abs(corrected) > abs(_pooled_z(0, 70, 22, 280)) * 0.999


def test_root_solves_laud_eq_3():
    s, v, mu3 = 0.03, 4e-4, 2e-7
    z = float(corrected_score(s, v, mu3))
    assert z == pytest.approx(s / v ** 0.5 - (z * z - 1) * \
                              mu3 / (6 * v ** 1.5), abs=1e-12)


def test_no_real_root_uses_the_vertex():
    # A = 1/6, B = 0.1, C = 5/6: B^2 - 4AC < 0, vertex -B / (2A) = -0.3.
    assert float(corrected_score(-1.0, 0.01, 0.01)) == pytest.approx(-0.3)


@pytest.mark.parametrize("args", [(0, 100, 0, 100), (100, 100, 100, 100), (3, 0, 4, 50)])
def test_no_variance_or_empty_arm_gives_zero(args):
    assert float(two_sample_score_z(*args)) == 0.0


def test_one_sample_empty_gives_zero():
    assert float(one_sample_score_z(0, 0, 0.1)) == 0.0


def test_vectorized_matches_scalar():
    x1, n1 = np.array([8, 35, 50]), np.array([70, 1400, 1000])
    x2, n2 = np.array([14, 112, 50]), np.array([280, 5600, 1000])
    z = two_sample_score_z(x1, n1, x2, n2)
    assert z.shape == (3,)
    for i in range(3):
        assert z[i] == float(two_sample_score_z(x1[i], n1[i], x2[i], n2[i]))


# --------------------------------------------------------------------------- #
#  The group-sequential engine uses the corrected score                       #
# --------------------------------------------------------------------------- #

def _frame(days, ctrl, chal):
    """ctrl / chal: (visitors per day, conversions per day)."""
    rows = []
    for d in range(1, days + 1):
        for name, (v, c) in (("Control", ctrl), ("B", chal)):
            rows.append(dict(measurement_date=pd.Timestamp(2026, 1, d), variant_name=name,
                             visitors=v * d, conversions=c * d))
    return pd.DataFrame(rows)


def test_engine_z_score_is_the_corrected_score():
    df = _frame(5, (400, 20), (100, 8))
    (traj,) = GSDEngine().process_test_trajectory(
        df, SeqTestType.MULTI_SAMPLE, 0.05, 2500, alternative=AlternativeHypothesis.GREATER)
    for look in traj.looks:
        expected = float(two_sample_score_z(
            look.conversions, look.visitors, look.control_conversions, look.control_visitors))
        assert look.z_score == pytest.approx(expected, rel=1e-12)


def test_engine_one_sample_z_score_is_the_corrected_score():
    df = pd.DataFrame([dict(measurement_date=pd.Timestamp(2026, 1, d), variant_name="B",
                            visitors=100 * d, conversions=3 * d) for d in range(1, 4)])
    (traj,) = GSDEngine().process_test_trajectory(
        df, SeqTestType.ONE_SAMPLE, 0.05, 300, baseline_cr=0.01)
    for look in traj.looks:
        expected = float(one_sample_score_z(look.conversions, look.visitors, 0.01))
        assert look.z_score == pytest.approx(expected, rel=1e-12)


def test_sparse_conversions_flag_on_the_last_look():
    sparse = GSDEngine().process_test_trajectory(
        _frame(2, (100, 1), (100, 2)), SeqTestType.MULTI_SAMPLE, 0.05, 400)[0]
    assert sparse.risk_flags == [RiskFlag.SPARSE_CONVERSIONS]
    # Sparse early, not at the last look: no flag.
    later = GSDEngine().process_test_trajectory(
        _frame(5, (100, 2), (100, 2)), SeqTestType.MULTI_SAMPLE, 0.05, 1000)[0]
    assert later.risk_flags == []


def test_sparse_conversions_flag_one_sample():
    df = pd.DataFrame([dict(measurement_date=pd.Timestamp(2026, 1, 1), variant_name="B",
                            visitors=200, conversions=2)])
    (traj,) = GSDEngine().process_test_trajectory(
        df, SeqTestType.ONE_SAMPLE, 0.05, 400, baseline_cr=0.01)
    assert traj.risk_flags == [RiskFlag.SPARSE_CONVERSIONS]
