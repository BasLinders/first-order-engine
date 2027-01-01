"""
``mean_comparisons`` on every route that tests means (docs/dev/derivations/continuous-means.md,
section 10), and those results as secondary and guardrail metrics of ``analyze()``.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from foe import analyze
from foe.analysis.metrics import read
from foe.continuous import ContinuousMetricEngine
from foe.core.models import ContinuousMetricConfig, EffectScale, MeanComparison, MetricSpec, RiskFlag


def run(groups, **kw):
    frame = pd.DataFrame([{"v": k, "y": y} for k, ys in groups.items() for y in ys])
    kw.setdefault("control_label", "A")
    return ContinuousMetricEngine.run_comparison_suite(
        frame, ContinuousMetricConfig(kpi="y", group_col="v", **kw))


def visitors(rng, n, spend, lift=1.0, conversion=0.05):
    return np.where(rng.random(n) < conversion, spend(rng, n) * lift, 0.0)


def gamma_spend(rng, n):
    return rng.gamma(2.0, 25.0, n)


def lognormal_spend(rng, n):
    return rng.lognormal(3.5, 1.0, n)


def test_welch_by_hand():
    # Means 2 and 5, variances 1 and 4, 3 values each: v = 1/3 + 4/3, df = (5/3)^2 / (17/18).
    from foe.continuous.comparisons import welch_mean_comparisons
    (row,) = welch_mean_comparisons(["A", "B"], [[1, 2, 3], [3, 5, 7]], "A")
    se, df = math.sqrt(5 / 3), (25 / 9) / (17 / 18)
    crit = stats.t.ppf(0.975, df)
    assert (row.method, row.mean_control, row.mean_variant) == ("welch", 2.0, 5.0)
    assert row.mean_diff == pytest.approx(3.0) and row.ratio == pytest.approx(2.5)
    assert (row.ci_low, row.ci_high) == pytest.approx((3 - crit * se, 3 + crit * se))
    assert row.p_value == pytest.approx(2 * stats.t.sf(3 / se, df))


ROUTES = {
    "welch": lambda rng, lift: ({"A": visitors(rng, 4000, gamma_spend),
                                 "B": visitors(rng, 4000, gamma_spend, lift)},
                                dict(unit="per_visitor")),
    "lognormal": lambda rng, lift: ({"A": lognormal_spend(rng, 400),
                                     "B": lognormal_spend(rng, 400) * lift}, {}),
    "pooled": lambda rng, lift: ({"A": rng.normal(50, 9, 300),
                                  "B": rng.normal(50, 9, 300) + 10 * (lift - 1)}, {}),
    "gamma": lambda rng, lift: ({"A": visitors(rng, 4000, gamma_spend),
                                 "B": visitors(rng, 4000, gamma_spend, lift)},
                                dict(unit="per_visitor", approach="gamma")),
    "count": lambda rng, lift: ({"A": rng.poisson(2.0, 500), "B": rng.poisson(2.0 * lift, 500)}, {}),
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("lift", (1.0, 1.35))
def test_two_variants_agree_with_the_route(route, lift):
    seen = 0
    for seed in range(12):
        groups, kw = ROUTES[route](np.random.default_rng(seed), lift)
        result = run(groups, **kw)
        (row,) = result.mean_comparisons
        if row.method != ("welch" if route == "count" else route):
            continue  # the data sent this seed down another route
        seen += 1
        assert row.p_value == pytest.approx(result.p_value, rel=1e-8, abs=1e-12)
        assert (row.ratio_ci_low > 1 or row.ratio_ci_high < 1) == result.is_significant
        if row.method != "gamma":
            assert (row.ci_low > 0 or row.ci_high < 0) == result.is_significant
        assert row.ci_low < row.mean_diff < row.ci_high
        assert row.ratio_ci_low < row.ratio < row.ratio_ci_high
        again = type(result).model_validate_json(result.model_dump_json())
        assert again.mean_comparisons == result.mean_comparisons
    assert seen >= 6


def test_gamma_difference_per_order_is_welchs():
    from foe.continuous.comparisons import gamma_mean_comparisons, welch_mean_comparisons
    from foe.continuous.gamma_means import fit_gamma_means
    from foe.core.models import AnalysisUnit
    rng = np.random.default_rng(3)
    groups = [rng.gamma(2, 25, 80), rng.gamma(2, 30, 60)]
    (g,) = gamma_mean_comparisons(
        fit_gamma_means(["A", "B"], groups, AnalysisUnit.PER_TRANSACTION), "A")
    (w,) = welch_mean_comparisons(["A", "B"], groups, "A")
    assert (g.ci_low, g.ci_high) == pytest.approx((w.ci_low, w.ci_high))


def test_no_rows_without_a_control_or_for_a_rank_test():
    rng = np.random.default_rng(4)
    groups = {"A": visitors(rng, 4000, gamma_spend),
                            "B": visitors(rng, 4000, gamma_spend)}
    assert run(groups, unit="per_visitor", control_label=None).mean_comparisons is None
    small = run({"A": [1.5, 2.25, 9.125], "B": [2.5, 3.75, 4.375]}, count_max_unique=1,
                count_max_unique_ratio=0.01)
    assert RiskFlag.RANK_TEST_FALLBACK in small.risk_flags and small.mean_comparisons is None
    with pytest.raises(ValueError, match="not one of the variants"):
        run(groups, unit="per_visitor", control_label="Z")


def test_ratio_without_a_bounded_interval_is_flagged():
    rng = np.random.default_rng(5)
    result = run({"A": rng.normal(0.01, 5, 300), "B": rng.normal(2, 5, 300)})
    (row,) = result.mean_comparisons
    assert (row.ratio_ci_low, row.ratio_ci_high) == (-math.inf, math.inf)
    assert RiskFlag.RELATIVE_INTERVAL_UNBOUNDED in result.risk_flags


@pytest.mark.parametrize("spend", (gamma_spend, lognormal_spend))
def test_revenue_as_secondary_and_guardrail_with_three_arms(spend):
    rng = np.random.default_rng(6)
    arms = {k: visitors(rng, 20000, spend, lift)
            for k, lift in (("A", 1.0), ("B", 1.6), ("C", 1.0))}
    result = run(arms, unit="per_visitor")
    counts = [int((y > 0).sum()) for y in arms.values()]
    out = analyze(list(arms), [20000] * 3, counts, secondary={"revenue": result},
                  metric_gate="none")
    (metric,) = out.secondary
    p = [m.p_value for m in result.mean_comparisons]
    assert [e.p_value for e in metric.effects] == p
    assert metric.adjusted_p_values == pytest.approx(
        [min(1.0, 2 * p[0]), max(min(1.0, 2 * p[0]), p[1])])
    assert metric.significant == [True, False]
    guarded = analyze(list(arms), [20000] * 3, counts, guardrails={"revenue": result},
                      metrics=[MetricSpec(name="revenue", role="guardrail", margin=0.5)])
    assert guarded.guardrails[0].outcomes[0].value == "non_inferior"


def test_relative_effect_needs_a_positive_control_mean():
    rng = np.random.default_rng(7)
    result = run({"A": rng.normal(-20, 5, 300),
                 "B": rng.normal(-25, 5, 300)}, unit="per_visitor")
    with pytest.raises(ValueError, match="use scale='difference'"):
        read(result, EffectScale.RELATIVE, "profit")
    assert read(result, EffectScale.DIFFERENCE, "profit").effects[0].estimate < 0


def test_rows_from_before_the_p_value():
    rng = np.random.default_rng(8)
    result = run({"A": rng.normal(50, 5, 300), "B": rng.normal(51, 5, 300)})
    old = result.model_dump()
    for row in old["mean_comparisons"]:
        del row["p_value"]
    old = type(result).model_validate(old)
    assert isinstance(old.mean_comparisons[0], MeanComparison)
    assert old.mean_comparisons[0].p_value is None
    assert read(old, EffectScale.DIFFERENCE, "y").effects[0].p_value == result.p_value
