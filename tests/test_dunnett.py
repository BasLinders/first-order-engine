"""
Dunnett's single-step test across challengers (roadmap item C2.1; derivation note
docs/dev/derivations/multiplicity.md, sections 3, 4 and 10).
"""

import numpy as np
import pandas as pd
import pytest

from foe.core.models import AlternativeHypothesis, Correction, ExperimentInput
from foe.frequentist import FrequentistEngine, apply_dunnett, apply_sidak
from foe.frequentist.decision_risk import assess_result_risk
from foe.stats.distributions import norm
from foe.stats.dunnett import dunnett_alpha, dunnett_critical, dunnett_loadings

TWO_SIDED = AlternativeHypothesis.TWO_SIDED
GREATER = AlternativeHypothesis.GREATER
LESS = AlternativeHypothesis.LESS

# Published critical values for equal arms, known variance (nu = infinity), alpha = 0.05, for
# k = 1..9 challengers: Ivanchenko & Yamnenko (2026), Table 3 (two-sided) and Table 1 (one-sided).
TWO_SIDED_TABLE = [1.960, 2.212, 2.349, 2.442, 2.511, 2.567, 2.613, 2.652, 2.686]
ONE_SIDED_TABLE = [1.645, 1.916, 2.062, 2.160, 2.234, 2.292, 2.340, 2.381, 2.417]


@pytest.mark.parametrize("k", range(1, 10))
def test_critical_values_match_the_published_tables(k):
    lam = dunnett_loadings(100, [100] * k)
    assert dunnett_critical(lam, 0.05) == pytest.approx(
        TWO_SIDED_TABLE[k - 1], abs=5e-4)
    assert dunnett_critical(lam, 0.05, False) == pytest.approx(
        ONE_SIDED_TABLE[k - 1], abs=5e-4)


def test_equal_arms_have_correlation_one_half():
    lam = dunnett_loadings(500, [500, 500])
    assert lam[0] * lam[1] == pytest.approx(0.5)


def test_one_challenger_is_the_normal_quantile():
    assert dunnett_critical([0.7], 0.05) == pytest.approx(norm.ppf(0.975), abs=1e-12)
    assert dunnett_critical([0.7], 0.05, False) == pytest.approx(
        norm.ppf(0.95), abs=1e-12)
    assert dunnett_alpha(100, [80], 0.05) == 0.05


def test_coverage_at_c_is_one_minus_alpha_by_simulation():
    # The critical value gives the stated joint coverage for statistics with correlation
    # lambda_i lambda_j (unequal arms), checked against draws of the joint normal.
    rng = np.random.default_rng(20261227)
    n0, ns = 3000, [1000, 2000, 500]
    lam = dunnett_loadings(n0, ns)
    corr = np.outer(lam, lam)
    np.fill_diagonal(corr, 1.0)
    z = rng.standard_normal((400_000, 3)) @ np.linalg.cholesky(corr).T
    c2 = dunnett_critical(lam, 0.05)
    c1 = dunnett_critical(lam, 0.05, False)
    se = (0.05 * 0.95 / len(z)) ** 0.5
    assert np.mean(np.abs(z).max(axis=1) >= c2) == pytest.approx(0.05, abs=4 * se)
    assert np.mean(z.max(axis=1) >= c1) == pytest.approx(0.05, abs=4 * se)


def test_critical_value_is_invariant_to_the_order_of_challengers():
    a = dunnett_critical(dunnett_loadings(1000, [200, 900, 4000]), 0.05)
    b = dunnett_critical(dunnett_loadings(1000, [4000, 200, 900]), 0.05)
    assert a == b


@pytest.mark.parametrize("two_sided", [True, False])
def test_critical_value_grows_with_k_and_with_the_control(two_sided):
    by_k = [dunnett_critical(dunnett_loadings(1, [1] * k), 0.05, two_sided)
                             for k in range(1, 8)]
    assert all(np.diff(by_k) > 0)
    by_control = [dunnett_critical(dunnett_loadings(n0, [1000] * 4), 0.05, two_sided)
                  for n0 in (250, 1000, 2000, 8000)]
    assert all(np.diff(by_control) > 0)


@pytest.mark.parametrize("sizes", [[1000] * 3, [1000] * 5, [2000, 1000, 1000, 1000],
                                   [500, 3000, 100, 50, 7000], [10, 10000, 20000]])
@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.2])
def test_dunnett_level_is_at_least_sidak_and_at_most_unadjusted(sizes, alpha):
    level = apply_dunnett(alpha, sizes)
    sidak = apply_sidak(alpha, len(sizes))
    assert sidak <= level < alpha
    assert apply_dunnett(alpha, sizes, GREATER) >= sidak


def test_level_from_the_critical_value():
    sizes = [2000, 1000, 1000, 1000, 1000]
    c = dunnett_critical(dunnett_loadings(2000, [1000] * 4), 0.05)
    assert apply_dunnett(0.05, sizes) == pytest.approx(2 * norm.sf(c), rel=1e-12)
    c1 = dunnett_critical(dunnett_loadings(2000, [1000] * 4), 0.05, False)
    assert apply_dunnett(0.05, sizes, GREATER) == pytest.approx(norm.sf(c1), rel=1e-12)
    assert apply_dunnett(0.05, sizes, LESS) == apply_dunnett(0.05, sizes, GREATER)
    # The prototype's value (derivation note, section 7.1): c = 2.4710 with the control twice
    # each of four challengers.
    assert c == pytest.approx(2.4710, abs=1e-4)


def test_two_variants_and_empty_arms():
    assert apply_dunnett(0.05, [1000, 900]) == 0.05
    # An empty challenger cannot be rejected and leaves the family.
    assert apply_dunnett(0.05, [1000, 1000, 0, 1000]
                         ) == apply_dunnett(0.05, [1000, 1000, 1000])
    assert apply_dunnett(0.05, [1000, 1000, 0]) == 0.05
    assert apply_dunnett(0.05, [0, 1000, 1000]) == apply_sidak(0.05, 3)


def test_near_unit_loadings_stay_accurate():
    # A tiny control makes the loadings close to 1 and the integrand steep; the coverage must
    # still be 1 - alpha. With correlation near 1 the comparisons nearly coincide, so c is close
    # to the single-comparison quantile.
    lam = dunnett_loadings(10, [10000, 10000, 10000])
    c = dunnett_critical(lam, 0.05)
    assert norm.ppf(0.975) < c < norm.ppf(0.975) + 0.05


@pytest.mark.parametrize("bad", [[], [0.0, 0.5], [0.5, 1.0], [1.2]])
def test_invalid_loadings_are_refused(bad):
    with pytest.raises(ValueError):
        dunnett_critical(bad, 0.05)


@pytest.mark.parametrize("args", [(0, [10, 10]), (10, [10, -1]), (10, []), (np.inf, [10, 10])])
def test_invalid_sizes_are_refused(args):
    with pytest.raises(ValueError):
        dunnett_loadings(*args)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1])
def test_invalid_alpha_is_refused(alpha):
    with pytest.raises(ValueError):
        dunnett_critical([0.7, 0.7], alpha)


# --------------------------------------------------------------------- #
#  Engines
# --------------------------------------------------------------------- #


def _input(**kw):
    base = dict(visitors=[10000, 10000, 10000, 10000], conversions=[300, 330, 352, 290])
    base.update(kw)
    return ExperimentInput(**base)


@pytest.mark.parametrize("alternative", [TWO_SIDED, GREATER])
def test_score_test_decides_at_dunnetts_level(alternative):
    data = _input(alternative=alternative)
    results = FrequentistEngine().run_synthesis(data)
    level = apply_dunnett(0.05, data.visitors, alternative)
    for r in results:
        s = r.analysis_settings
        assert s.correction == Correction.DUNNETT
        assert s.alpha == pytest.approx(0.05)
        assert s.alpha_per_comparison == pytest.approx(level)
        assert r.is_significant == (r.p_value < level)
        # The interval at 1 - level excludes 0 exactly when the test rejects.
        lo, hi = r.ci_diff
        assert r.is_significant == (lo > 0 or hi < 0)


def test_score_test_with_two_variants_is_uncorrected():
    r = FrequentistEngine().run_synthesis(
        _input(visitors=[1000, 1000], conversions=[30, 45]))[0]
    assert r.analysis_settings.correction == Correction.NONE
    assert r.analysis_settings.alpha_per_comparison == pytest.approx(0.05)


def test_exact_test_keeps_sidak():
    from foe.frequentist import BoschlooEngine

    data = _input(visitors=[200, 200, 200], conversions=[10, 20, 12])
    r = BoschlooEngine().run(data)[0]
    assert r.analysis_settings.correction == Correction.SIDAK
    assert r.alpha == pytest.approx(apply_sidak(0.05, 3))


def test_lin_adjustment_uses_the_fitted_arm_sizes():
    rng = np.random.default_rng(7)
    arms = np.repeat(["a_control", "b", "c"], [3000, 1500, 1500])
    pre = rng.normal(10, 2, arms.size)
    y = pre + rng.normal(0, 1, arms.size)
    df = pd.DataFrame({"variant": arms, "pre": pre, "y": y})
    df.loc[:199, "y"] = np.nan  # 200 control rows drop out of the fit
    rows = FrequentistEngine.run_lin_adjustment(
        df, "y", "pre", control_label="a_control")
    level = apply_dunnett(0.05, [2800, 1500, 1500])
    for r in rows:
        assert r.alpha == pytest.approx(level)
        assert r.analysis_settings.correction == Correction.DUNNETT
        assert r.is_significant == (r.p_value < level)


def test_decision_risk_uses_the_same_level():
    data = _input()
    result = FrequentistEngine().run_synthesis(data)[1]
    out = assess_result_risk(data, result, mde_relative=0.1, prior=0.3)
    assert out["alpha"] == pytest.approx(result.analysis_settings.alpha_per_comparison)
