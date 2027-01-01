"""
Tests on one sample and on paired samples, foe.hypothesis (roadmap C8.1,
docs/dev/derivations/sample-tests.md). Published values are in tests/worked_cases
(NIST e-Handbook, Fagerland et al. 2013); rates over grids in
tests/calibration/test_sample_tests.py.
"""

import json
import math

import numpy as np
import pytest
import scipy.stats as sps

import foe.hypothesis as hyp
from foe.core.models import RiskFlag, SampleTestMethod, SampleTestResult
from foe.schemas import from_json, to_json
from foe.stats import distributions as dist
from foe.stats import sample_tests as st


# --------------------------------------------------------------------------------------- #
# Distributions added for this item
# --------------------------------------------------------------------------------------- #


@pytest.mark.parametrize("df", [1, 2, 9, 30, 1e4])
def test_t_distribution_matches_the_reference(df):
    x = np.array([-40, -3, -1, 0, 0.5, 2, 10, 1e6])
    assert np.allclose(dist.t.sf(x, df), sps.t.sf(x, df), rtol=1e-12, atol=1e-300)
    q = np.array([1e-12, 0.001, 0.025, 0.3, 0.5, 0.7, 0.975, 0.999999])
    assert np.allclose(dist.t.ppf(q, df), sps.t.ppf(q, df), rtol=1e-10)


@pytest.mark.parametrize("n,p", [(10, 0.3), (500, 0.01), (7, 0.5), (20, 0.0), (20, 1.0)])
def test_binomial_matches_the_reference(n, p):
    k = np.arange(-1, n + 2)
    assert np.allclose(dist.binom.pmf(k, n, p), sps.binom.pmf(
        k, n, p), rtol=1e-11, atol=1e-300)
    assert np.allclose(dist.binom.cdf(k, n, p), sps.binom.cdf(
        k, n, p), rtol=1e-11, atol=1e-300)
    assert np.allclose(dist.binom.sf(k, n, p), sps.binom.sf(
        k, n, p), rtol=1e-11, atol=1e-300)


# --------------------------------------------------------------------------------------- #
# The statistics invert into their intervals
# --------------------------------------------------------------------------------------- #


@pytest.mark.parametrize("n", [1, 2, 5, 10, 37, 200, 5000])
def test_the_score_statistic_decreases_in_p0(n):
    for x in sorted({0, 1, n // 3, n // 2, n - 1, n}):
        z = [st.rate_score_z(x, n, p) for p in np.linspace(1e-6, 1 - 1e-6, 801)]
        assert np.all(np.diff(z) <= 1e-9), (x, n)


@pytest.mark.parametrize("n", [5, 20, 100, 1000])
def test_tangos_statistic_decreases_in_lambda(n):
    step = max(1, n // 7)
    for b in range(0, n + 1, step):
        for c in range(0, n - b + 1, step):
            z = [st.tango_z(b, c, n, lam)
                            for lam in np.linspace(-1 + 1e-6, 1 - 1e-6, 801)]
            assert np.all(np.diff(z) <= 1e-9), (b, c, n)


@pytest.mark.parametrize("method", ["score", "exact", "mid-p"])
@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_a_rate_test_and_its_interval_agree(method, alternative):
    for x, n in [(0, 12), (3, 12), (12, 12), (17, 230), (115, 230)]:
        for p0 in (0.01, 0.07, 0.3, 0.5, 0.93):
            r = hyp.test_rate(x, n, null_value=p0, method=method,
                              alternative=alternative)
            outside = not r.ci[0] <= p0 <= r.ci[1]
            boundary = min(abs(p0 - r.ci[0]), abs(p0 - r.ci[1])) < 1e-9
            assert boundary or outside == r.is_significant, (x, n, p0)


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_tangos_test_and_interval_agree(alternative):
    for b, c, n in [(0, 0, 30), (1, 7, 21), (6, 16, 161), (25, 3, 60), (40, 40, 80)]:
        for lam0 in (-0.4, -0.1, 0.0, 0.05, 0.3):
            r = hyp.test_paired_rates(b, c, n, null_value=lam0, alternative=alternative)
            outside = not r.ci[0] <= lam0 <= r.ci[1]
            boundary = min(abs(lam0 - r.ci[0]), abs(lam0 - r.ci[1])) < 1e-9
            assert boundary or outside == r.is_significant, (b, c, n, lam0)


def test_tangos_statistic_on_arrays_equals_the_scalar():
    b, c = np.meshgrid(np.arange(0, 31), np.arange(0, 31))
    keep = b + c <= 40
    for lam in (-0.6, -0.05, 0.0, 0.2, 0.9):
        z = st.tango_z_array(b[keep], c[keep], 40, lam)
        ref = [st.tango_z(int(x), int(y), 40, lam) for x, y in zip(b[keep], c[keep])]
        assert np.allclose(z, ref, rtol=1e-13, atol=0.0)


def test_tango_at_zero_is_mcnemar():
    for b, c in [(1, 7), (6, 16), (30, 18)]:
        assert st.tango_z(b, c, 200, 0.0) == pytest.approx(
            (b - c) / math.sqrt(b + c), rel=1e-12)


def test_exact_interval_is_clopper_pearson():
    r = hyp.test_rate(7, 40, null_value=0.1, method="exact")
    lo, hi = sps.beta.ppf(0.025, 7, 34), sps.beta.ppf(0.975, 8, 33)
    assert r.ci == pytest.approx((lo, hi), rel=1e-10)
    # Twice the smaller tail (Fagerland et al. 2013, eq. 4), not the reference's likelihood rule.
    tails = sps.binom.sf(6, 40, 0.1), sps.binom.cdf(7, 40, 0.1)
    assert r.p_value == pytest.approx(min(1.0, 2 * min(tails)), rel=1e-12)


def test_mid_p_interval_has_the_stated_tails():
    x, n = 3, 25
    r = hyp.test_rate(x, n, null_value=0.2, method="mid-p")
    lo, hi = r.ci
    assert sps.binom.sf(x, n, lo) + 0.5 * sps.binom.pmf(x, n,
                        lo) == pytest.approx(0.025, rel=1e-8)
    assert sps.binom.cdf(x - 1, n, hi) + 0.5 * sps.binom.pmf(x, n, hi) == \
        pytest.approx(0.025, rel=1e-8)


# --------------------------------------------------------------------------------------- #
# One rate
# --------------------------------------------------------------------------------------- #


def test_rate_from_values_equals_rate_from_counts():
    values = [1] * 4 + [0] * 16
    a = hyp.test_rate(values=values, null_value=0.1)
    b = hyp.test_rate(4, 20, null_value=0.1)
    assert (a.p_value, a.ci, a.estimate) == (b.p_value, b.ci, b.estimate)
    shuffled = hyp.test_rate(values=values[::-1], null_value=0.1)
    assert shuffled.analysis_settings.input_hash == a.analysis_settings.input_hash


def test_rate_ends_and_one_sided_bounds():
    r = hyp.test_rate(0, 50, null_value=0.05)
    assert r.ci[0] == 0.0 and 0.0 < r.ci[1] < 0.1
    r = hyp.test_rate(50, 50, null_value=0.95)
    assert r.ci[1] == 1.0
    g = hyp.test_rate(30, 100, null_value=0.2, alternative="greater")
    assert g.ci[1] == 1.0 and g.is_significant
    t = hyp.test_rate(30, 100, null_value=0.2)
    assert g.ci[0] > t.ci[0] and g.p_value == pytest.approx(t.p_value / 2, rel=1e-12)
    le = hyp.test_rate(30, 100, null_value=0.2, alternative="less")
    assert le.ci[0] == 0.0 and not le.is_significant


def test_rate_flags_sparse_counts():
    assert hyp.test_rate(4, 1000, null_value=0.01).risk_flags == [
                         RiskFlag.SPARSE_CONVERSIONS]
    assert hyp.test_rate(996, 1000, null_value=0.99).risk_flags == [
                         RiskFlag.SPARSE_CONVERSIONS]
    assert hyp.test_rate(5, 1000, null_value=0.01).risk_flags == []


@pytest.mark.parametrize("kwargs", [
    dict(events=5, n=3, null_value=0.5),
    dict(events=-1, n=3, null_value=0.5),
    dict(events=1.5, n=3, null_value=0.5),
    dict(events=1, n=0, null_value=0.5),
    dict(events=1, n=3, null_value=0.0),
    dict(events=1, n=3, null_value=1.0),
    dict(events=1, n=3, null_value=0.5, method="wald"),
    dict(events=1, n=3, null_value=0.5, alternative="up"),
    dict(events=1, n=3, null_value=0.5, alpha=1.0),
    dict(events=1, n=3, values=[1, 0, 0], null_value=0.5),
    dict(values=[1, 0, 2], null_value=0.5),
    dict(values=[1, 0, float("nan")], null_value=0.5),
])
def test_rate_refuses_bad_input(kwargs):
    with pytest.raises(ValueError):
        hyp.test_rate(**kwargs)


# --------------------------------------------------------------------------------------- #
# One mean
# --------------------------------------------------------------------------------------- #


def test_mean_takes_the_lognormal_route_on_lognormal_data():
    x = np.random.default_rng(1).lognormal(0.0, 1.0, 200)
    r = hyp.test_mean(x, null_value=1.0)
    assert r.method == SampleTestMethod.LOGNORMAL
    assert r.diagnostics["route"] == "lognormal" and r.diagnostics["unit"] == "per_transaction"
    assert r.analysis_settings.n_samples == r.diagnostics["draws"]
    assert r.ci[0] < r.estimate < r.ci[1]
    # fixed seed, same answer
    assert hyp.test_mean(x, null_value=1.0).p_value == r.p_value
    assert hyp.test_mean(x[::-1], null_value=1.0).p_value == r.p_value  # row order free


def test_mean_with_zeros_is_per_visitor():
    rng = np.random.default_rng(2)
    x = np.where(rng.random(3000) < 0.05, rng.lognormal(0.0, 1.0, 3000), 0.0)
    r = hyp.test_mean(x, null_value=0.08)
    assert r.method == SampleTestMethod.LOGNORMAL and r.diagnostics["unit"] == "per_visitor"
    assert r.estimate == pytest.approx(x.mean(), rel=0.2)


@pytest.mark.parametrize("values,null,reason", [
    (np.random.default_rng(3).normal(0, 1, 50), 0.1, "negative values"),
    (np.random.default_rng(4).lognormal(0, 1, 50), -1.0, "null value not positive"),
    (np.random.default_rng(5).gamma(0.3, 1.0, 2000), 0.3, "check"),
    ([1.0, 2.0, 3.0, 4.0, 5.0], 2.0, "check"),
])
def test_mean_takes_the_t_test_otherwise(values, null, reason):
    r = hyp.test_mean(values, null_value=null)
    assert r.method == SampleTestMethod.T and r.diagnostics["reason"] == reason
    x = np.asarray(values, dtype=float)
    ref = sps.ttest_1samp(x, null)
    assert r.statistic == pytest.approx(ref.statistic, rel=1e-10)
    assert r.p_value == pytest.approx(ref.pvalue, rel=1e-9)


def test_mean_from_summaries_is_the_t_test():
    x = np.array([50, 48, 44, 56, 61, 52, 53, 55, 67, 51], dtype=float)
    a = hyp.test_mean(n=10, mean=x.mean(), sd=x.std(ddof=1), null_value=50)
    b = hyp.test_mean(x, null_value=50, method="t")
    assert a.diagnostics["reason"] == "summaries"
    assert a.p_value == pytest.approx(b.p_value, rel=1e-12)
    assert a.ci == pytest.approx(b.ci, rel=1e-12)


def test_one_sided_t_bounds():
    x = [2.1, 2.5, 1.9, 2.8, 2.6, 2.2]
    g = hyp.test_mean(x, null_value=2.0, alternative="greater", method="t")
    assert g.ci[1] == math.inf
    assert g.p_value == pytest.approx(
        sps.ttest_1samp(x, 2.0, alternative="greater").pvalue)
    le = hyp.test_mean(x, null_value=2.0, alternative="less", method="t")
    assert le.ci[0] == -math.inf


def test_mean_without_variance_gives_no_test():
    r = hyp.test_mean([3, 3, 3], null_value=2)
    assert r.p_value is None and r.ci is None and not r.is_significant
    assert r.risk_flags == [RiskFlag.INSUFFICIENT_VARIANCE]
    assert "No test" in r.conclusion


@pytest.mark.parametrize("kwargs", [
    dict(values=[1.0], null_value=0.0),
    dict(values=[1.0, float("nan")], null_value=0.0),
    dict(values=[1.0, 2.0], n=2, null_value=0.0),
    dict(n=10, mean=1.0, null_value=0.0),
    dict(values=[1.0, 2.0], null_value=0.0, method="lognormal"),
    dict(values=[1.0, 2.0], null_value=float("inf")),
])
def test_mean_refuses_bad_input(kwargs):
    with pytest.raises(ValueError):
        hyp.test_mean(**kwargs)


# --------------------------------------------------------------------------------------- #
# Paired rates and means
# --------------------------------------------------------------------------------------- #


def test_paired_rates_input_forms_agree():
    first = [1] * 8 + [1] * 1 + [0] * 7 + [0] * 12
    second = [1] * 8 + [0] * 1 + [1] * 7 + [0] * 12
    a = hyp.test_paired_rates(table=[[8, 1], [7, 12]])
    b = hyp.test_paired_rates(1, 7, 28)
    c = hyp.test_paired_rates(first=first, second=second)
    assert a.p_value == b.p_value == c.p_value and a.ci == b.ci == c.ci
    assert a.analysis_settings.input_hash == b.analysis_settings.input_hash
    assert a.diagnostics == {"b": 1, "c": 7, "interval_method": "tango"}


def test_paired_rates_without_discordant_pairs():
    r = hyp.test_paired_rates(0, 0, 40)
    assert r.p_value == 1.0 and r.statistic == 0.0
    assert r.ci[0] < 0.0 < r.ci[1] and r.ci[0] == pytest.approx(-r.ci[1])
    assert r.risk_flags == [RiskFlag.SPARSE_CONVERSIONS]
    assert hyp.test_paired_rates(0, 0, 40, method="exact").p_value == 1.0


def test_exact_and_mid_p_paired_one_sided():
    r = hyp.test_paired_rates(9, 2, 50, method="exact", alternative="greater")
    assert r.p_value == pytest.approx(sps.binom.sf(8, 11, 0.5), rel=1e-12)
    m = hyp.test_paired_rates(9, 2, 50, method="mid-p", alternative="greater")
    assert m.p_value == pytest.approx(
        r.p_value - 0.5 * sps.binom.pmf(9, 11, 0.5), rel=1e-12)


@pytest.mark.parametrize("kwargs", [
    dict(b=3, c=4, n=5),
    dict(b=3, c=4, n=50, null_value=1.0),
    dict(b=3, c=4, n=50, null_value=0.1, method="exact"),
    dict(b=3, c=4, n=50, table=[[1, 3], [4, 42]]),
    dict(table=[[1, 2, 3], [4, 5, 6]]),
    dict(first=[1, 0], second=[1]),
    dict(first=[1, 0]),
    dict(b=3, c=None, n=50),
])
def test_paired_rates_refuses_bad_input(kwargs):
    with pytest.raises(ValueError):
        hyp.test_paired_rates(**kwargs)


def test_paired_means_is_the_t_test_on_the_differences():
    rng = np.random.default_rng(6)
    a = rng.normal(10, 2, 30)
    b = a + rng.normal(0.5, 1, 30)
    r = hyp.test_paired_means(a, b)
    ref = sps.ttest_rel(a, b)
    assert r.statistic == pytest.approx(ref.statistic, rel=1e-10)
    assert r.p_value == pytest.approx(ref.pvalue, rel=1e-9)
    d = hyp.test_paired_means(differences=a - b)
    s = hyp.test_paired_means(n=30, mean=(a - b).mean(), sd=(a - b).std(ddof=1))
    assert d.p_value == pytest.approx(r.p_value, rel=1e-12)
    assert s.p_value == pytest.approx(r.p_value, rel=1e-12)
    shifted = hyp.test_paired_means(a, b, null_value=-0.5)
    assert shifted.p_value == pytest.approx(
        sps.ttest_1samp(a - b, -0.5).pvalue, rel=1e-9)


@pytest.mark.parametrize("kwargs", [
    dict(first=[1.0, 2.0], second=[1.0]),
    dict(first=[1.0, 2.0]),
    dict(first=[1.0, 2.0], second=[1.0, 3.0], differences=[0.0, -1.0]),
    dict(differences=[1.0]),
])
def test_paired_means_refuses_bad_input(kwargs):
    with pytest.raises(ValueError):
        hyp.test_paired_means(**kwargs)


# --------------------------------------------------------------------------------------- #
# Contract
# --------------------------------------------------------------------------------------- #


def test_results_round_trip_through_json_and_give_arrays():
    results = [
        hyp.test_rate(4, 20, null_value=0.1, alternative="greater"),
        hyp.test_mean([3, 3, 3], null_value=2),
        hyp.test_paired_rates(1, 7, 21, look_id="look-1"),
        hyp.test_mean(np.random.default_rng(1).lognormal(0, 1, 100), null_value=1.0),
    ]
    for r in results:
        back = from_json("SampleTestResult", to_json(r))
        assert back == r
        json.loads(to_json(r))
        arrays = r.to_arrays()
        assert set(arrays) >= {"estimate", "ci_lower",
                   "ci_upper", "p_value", "statistic"}
        assert all(a.shape == (1,) and a.dtype == float for a in arrays.values())
    assert results[2].analysis_settings.look_id == "look-1"
    assert math.isnan(results[1].to_arrays()["p_value"][0])


def test_the_functions_are_not_collected_as_tests():
    for f in (hyp.test_rate, hyp.test_mean, hyp.test_paired_rates, hyp.test_paired_means):
        assert f.__test__ is False


def test_conclusion_quotes_the_numbers():
    r = hyp.test_rate(4, 20, null_value=0.1)
    assert "0.2 (4 of 20)" in r.conclusion and "p = 0.1626" in r.conclusion
    assert "do not show" in r.conclusion
    assert isinstance(r, SampleTestResult)
