"""
The fixed-horizon test of a mean per visitor from sums (roadmap item A12;
docs/dev/design/continuous-primary.md).
"""

import math

import numpy as np
import pytest
from scipy import stats
from scipy.stats import normaltest

from foe.continuous import ContinuousMetricEngine
from foe.continuous.comparisons import welch_mean_comparisons
from foe.continuous.lognormal import lognormal_mean_comparisons, lognormal_means_test
from foe.core.models import AnalysisUnit, Correction, MeanSums, MeanTestResult, RiskFlag
from foe.schemas import from_json, to_json

run = ContinuousMetricEngine.mean_test_from_sums


def revenue(rng, n, spend="lognormal", lift=1.0, conversion=0.05):
    draw = rng.lognormal(
        3.5, 1.0, n) if spend == "lognormal" else rng.gamma(2.0, 25.0, n)
    return np.where(rng.random(n) < conversion, draw * lift, 0.0)


def arms(rng, sizes=(8000, 8000), **kw):
    lifts = kw.pop("lifts", (1.0,) * len(sizes))
    return {label: revenue(rng, n, lift=lift, **kw)
            for label, n, lift in zip("ABCD", sizes, lifts)}


def sums(groups, logs=True):
    out = [MeanSums.from_values(k, v) for k, v in groups.items()]
    if logs:
        return out
    drop = {"sum_log", "sum_log_sq", "sum_log_cube", "sum_log_fourth"}
    return [MeanSums(**s.model_dump(exclude=drop)) for s in out]


# --------------------------------------------------------------------- #
#  Against the tests on rows
# --------------------------------------------------------------------- #

def test_welch_by_hand():
    # Means 2 and 5, variances 1 and 4, 3 values each: v = 1/3 + 4/3, df = (5/3)^2 / (17/18).
    (r,) = run(sums({"A": [1, 2, 3], "B": [3, 5, 7]}))
    se, df = math.sqrt(5 / 3), (25 / 9) / (17 / 18)
    crit = stats.t.ppf(0.975, df)
    assert (r.route, r.route_reason, r.check_p_value) == (
        "normal", "check_not_possible", None)
    assert (r.control_mean, r.mean, r.absolute_diff) == pytest.approx((2.0, 5.0, 3.0))
    assert r.uplift == pytest.approx(1.5)
    assert r.ci_diff == pytest.approx((3 - crit * se, 3 + crit * se))
    assert r.p_value == pytest.approx(2 * stats.t.sf(3 / se, df))


def test_welch_matches_the_rows():
    data = arms(np.random.default_rng(1), (8000, 2000, 4000),
                spend="gamma", lifts=(1, 1.4, 0.9))
    found = run(sums(data))
    rows = welch_mean_comparisons(list(data), list(data.values()), "A", 0.05 / 2)
    assert [r.route_reason for r in found] == ["check_failed"] * 2
    for r, row in zip(found, rows):
        assert r.variant_label == row.variant
        assert r.ci_diff == pytest.approx((row.ci_low, row.ci_high), rel=1e-9)
        assert r.ci_relative == pytest.approx((row.ratio_ci_low - 1, row.ratio_ci_high - 1),
                                              rel=1e-9)
        assert r.p_value == pytest.approx(row.p_value, rel=1e-9)


def test_lognormal_matches_the_rows_to_monte_carlo_error():
    data = arms(np.random.default_rng(4), (8000, 3000, 8000), lifts=(1, 1.25, 1.1))
    found = run(sums(data))
    test = lognormal_means_test(list(data), list(
        data.values()), AnalysisUnit.PER_VISITOR)
    rows = lognormal_mean_comparisons(test, "A", 0.05 / 2)
    assert [r.route_reason for r in found] == ["check_passed"] * 2
    for r, row in zip(found, rows):
        assert r.mean == pytest.approx(row.mean_variant, rel=1e-9)
        assert r.control_mean == pytest.approx(row.mean_control, rel=1e-9)
        assert r.p_value == pytest.approx(row.p_value, abs=0.01)
        width = row.ci_high - row.ci_low
        assert r.ci_diff == pytest.approx((row.ci_low, row.ci_high), abs=0.03 * width)
        assert np.add(r.ci_relative, 1) == pytest.approx((row.ratio_ci_low, row.ratio_ci_high),
                                                         rel=0.02)


@pytest.mark.parametrize("spend", ["lognormal", "gamma"])
def test_route_is_that_of_the_rows(spend):
    rng = np.random.default_rng(7)
    level = 1 - 0.95 ** 0.5
    for _ in range(20):
        data = arms(rng, (3000, 3000), spend=spend)
        p = min(normaltest(np.log(x[x > 0])).pvalue for x in data.values())
        (r,) = run(sums(data))
        assert r.check_p_value == pytest.approx(p, rel=1e-6)
        assert r.route == ("lognormal" if p >= level else "normal")


# --------------------------------------------------------------------- #
#  Route
# --------------------------------------------------------------------- #

def test_route_given():
    data = sums(arms(np.random.default_rng(4)))
    for route in ("normal", "lognormal"):
        (r,) = run(data, route=route)
        assert (r.route, r.route_reason, r.check_p_value) == (route, "given", None)
        assert r.analysis_settings.route == route


def test_without_log_sums_it_is_welch():
    data = arms(np.random.default_rng(4))
    (r,) = run(sums(data, logs=False))
    assert (r.route, r.route_reason) == ("normal", "no_log_sums")
    (same,) = run(sums(data), route="normal")
    assert (r.p_value, r.ci_diff) == (same.p_value, same.ci_diff)
    with pytest.raises(ValueError, match="sums of logs"):
        run(sums(data, logs=False), route="lognormal")
    with pytest.raises(ValueError, match="every variant, or for none"):
        run([sums(data)[0], sums(data, logs=False)[1]])


def test_refunds_take_welch():
    data = arms(np.random.default_rng(4))
    data["B"][:3] = -20.0
    (r,) = run(sums(data))
    assert (r.route, r.route_reason) == ("normal", "check_not_possible")
    with pytest.raises(ValueError, match="no negative ones"):
        run(sums(data), route="lognormal")


# --------------------------------------------------------------------- #
#  Alternative, correction, consistency
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("spend", ["lognormal", "gamma"])
def test_one_sided(spend):
    data = sums(arms(np.random.default_rng(4), spend=spend, lifts=(1, 1.15)))
    (two,), (up,), (down,) = (run(data, alternative=a)
     for a in ("two-sided", "greater", "less"))
    assert up.p_value + down.p_value == pytest.approx(1.0, abs=1e-9)
    assert two.p_value == pytest.approx(2 * min(up.p_value, down.p_value))
    assert up.ci_diff[1] == math.inf and down.ci_diff[0] == -math.inf
    assert up.ci_relative[1] == math.inf and down.ci_relative[0] == -math.inf
    (wide,) = run(data, alpha=0.1)
    assert up.ci_diff[0] == pytest.approx(wide.ci_diff[0])
    assert down.ci_relative[1] == pytest.approx(wide.ci_relative[1])


def test_bonferroni_and_the_intervals_agree_with_the_decision():
    rng = np.random.default_rng(11)
    seen = set()
    for i in range(60):
        data = sums(arms(rng, (4000,) * 4, spend=("lognormal", "gamma")[i % 2],
                         lifts=(1, 1.25, 0.75, 1)))
        for r in run(data):
            s = r.analysis_settings
            assert (s.correction, s.alpha_per_comparison) == (
                Correction.BONFERRONI, 0.05 / 3)
            assert r.is_significant == (r.p_value < 0.05 / 3)
            for low, high in (r.ci_diff, r.ci_relative):
                assert r.is_significant == (low > 0 or high < 0)
            if r.is_significant:
                assert ("higher" if r.ci_diff[0] > 0 else "lower") in r.conclusion
            assert "tested at 0.01667" in r.conclusion
            seen.add((r.route.value, r.is_significant))
    assert len(seen) == 4
    (one,) = run(data[:2])
    assert one.analysis_settings.correction == Correction.NONE
    assert "tested at" not in one.conclusion


def test_order_and_names_of_the_challengers_change_nothing():
    data = sums(arms(np.random.default_rng(4), (4000,) * 3, lifts=(1, 1.2, 0.9)))
    b, c = run(data)
    c2, b2 = run([data[0], data[2].model_copy(update={"label": "x"}), data[1]])
    assert (b.p_value, b.ci_diff) == (b2.p_value, b2.ci_diff)
    assert (c.p_value, c.ci_relative) == (c2.p_value, c2.ci_relative)
    assert b.analysis_settings.input_hash != b2.analysis_settings.input_hash
    renamed = [s.model_copy(update={"label": s.label * 2}) for s in data]
    assert run(renamed)[
               0].analysis_settings.input_hash == b.analysis_settings.input_hash


@pytest.mark.parametrize("spend", ["lognormal", "gamma"])
def test_currency(spend):
    data = arms(np.random.default_rng(4), spend=spend, lifts=(1, 1.2))
    (a,) = run(sums(data))
    (b,) = run(sums({k: 110.0 * v for k, v in data.items()}))
    assert a.route == b.route
    exact = spend == "gamma"
    assert b.p_value == pytest.approx(
        a.p_value, **({"rel": 1e-7} if exact else {"abs": 0.01}))
    assert b.uplift == pytest.approx(a.uplift)
    assert np.divide(b.ci_diff, 110) == pytest.approx(
        a.ci_diff, abs=1e-7 if exact else 0.03 * (a.ci_diff[1] - a.ci_diff[0]))


# --------------------------------------------------------------------- #
#  Edge cases and input
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("values", [(0.0, 0.0), (0.1, 0.1), (0.1, 0.3)])
def test_no_variance_is_no_test(values):
    (r,) = run(sums({"A": np.full(1000, values[0]), "B": np.full(1000, values[1])}))
    assert r.risk_flags == [RiskFlag.INSUFFICIENT_VARIANCE]
    assert (r.p_value, r.is_significant, r.ci_diff) == (
        1.0, False, (-math.inf, math.inf))
    assert (r.uplift is None) == (values[0] == 0) and "No test" in r.conclusion


def test_relative_effects_without_a_positive_or_precise_control():
    rng = np.random.default_rng(3)
    (r,) = run(sums({"A": rng.normal(-1, 1, 500), "B": rng.normal(1, 1, 500)}))
    assert (r.uplift, r.ci_relative, r.ci_relative_method) == (None, None, None)
    assert r.is_significant and r.risk_flags == []
    (r,) = run(sums({"A": [0, 0, 0, 0, 1.0], "B": [0, 1, 0, 2.0, 1]}))
    assert r.ci_relative == (-math.inf, math.inf)
    assert r.risk_flags == [RiskFlag.RELATIVE_INTERVAL_UNBOUNDED]


def test_look_id_and_json():
    found = run(sums(arms(np.random.default_rng(4), (4000,) * 3)),
                look_id="day 7", kpi="revenue")
    assert all(r.risk_flags == [RiskFlag.FIXED_HORIZON_PEEKING] for r in found)
    assert "revenue per visitor" in found[0].conclusion
    assert from_json("MeanTestResult", to_json(found)) == found
    assert isinstance(found[0], MeanTestResult)


GOOD = dict(label="A", units=100, positive_units=2, sum=30.0, sum_sq=500.0,
            sum_log=math.log(200), sum_log_sq=math.log(10) ** 2 + math.log(20) ** 2,
            sum_log_cube=math.log(10) ** 3 + math.log(20) ** 3,
            sum_log_fourth=math.log(10) ** 4 + math.log(20) ** 4)


def test_from_values_gives_the_sums():
    s = MeanSums.from_values("A", [10.0, 20.0] + [0.0] * 98)
    assert s.model_dump() == pytest.approx(MeanSums(**GOOD).model_dump())
    with pytest.raises(ValueError, match="finite"):
        MeanSums.from_values("A", [1.0, math.nan])


@pytest.mark.parametrize("change, match", [
    ({"positive_units": 101}, "exceed units"),
    ({"sum_sq": 449.0}, "too small"),
    ({"positive_units": 0}, "too small"),
    ({"sum": 0.0}, "sign of sum"),
    ({"sum": -30.0}, "sign of sum"),
    ({"sum": 0.0, "sum_sq": 0.0}, "sum_sq 0"),
    ({"sum_log": None}, "or none"),
    ({"sum_log": 5.9, "sum_log_sq": 17.5, "sum_log_cube": 52.0, "sum_log_fourth": 155.0},
     "too large for sum"),
    ({"sum_log_sq": 1.0}, "contradict"),
    ({"sum": math.inf}, "finite"),
    ({"units": 1}, "greater than or equal to 2"),
])
def test_impossible_sums_are_refused(change, match):
    MeanSums(**GOOD)
    with pytest.raises(ValueError, match=match):
        MeanSums(**{**GOOD, **change})


def test_bad_calls():
    a, b = sums(arms(np.random.default_rng(4)))
    for call, match in [
        (lambda: run([a]), "at least two"),
        (lambda: run([a, a]), "unique"),
        (lambda: run([a, b], alpha=1.0), "alpha"),
        (lambda: run([a, b], route="gamma"), "gamma"),
    ]:
        with pytest.raises(ValueError, match=match):
            call()
