"""Lognormal test of means (roadmap C1.11, docs/dev/derivations/continuous-means.md)."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import normaltest

from foe.continuous import ContinuousMetricEngine
from foe.continuous import lognormal as ln
from foe.continuous.paths import looks_lognormal
from foe.core.models import AnalysisUnit, ContinuousMetricConfig

GROUP_COL = "experience_variant_label"


def _logs_with(mean, sd, n):
    """Positive values whose logs have exactly this mean and sample sd."""
    z = np.linspace(-1.0, 1.0, n)
    z = (z - z.mean()) / z.std(ddof=1)
    return np.exp(mean + sd * z)


@pytest.mark.parametrize("n, upper, tol", [(3, 3.718, 0.04), (5, 1.948, 0.01), (10, 1.517, 0.005)])
def test_one_mean_upper_limit_matches_krishnamoorthy_mathew(n, upper, tol):
    """
    Krishnamoorthy & Mathew (2003, section 2.1, after eq. (2.7)): with ybar = 1, s = 0.5 the 95%
    upper limit for eta = mu + sigma^2 / 2 is 3.718 (n = 3), 1.948 (n = 5) and 1.517 (n = 10).
    """
    rng = np.random.default_rng(ln.SEED)
    _, _, t = ln._draws(rng, _logs_with(1.0, 0.5, n), AnalysisUnit.PER_TRANSACTION)
    assert np.quantile(t, 0.95) == pytest.approx(upper, abs=tol)


def test_same_data_same_answer():
    rng = np.random.default_rng(1)
    groups = [rng.lognormal(0, 1, 300), rng.lognormal(0.1, 1, 300)]
    a = ln.lognormal_means_test(["A", "B"], groups, AnalysisUnit.PER_TRANSACTION)
    b = ln.lognormal_means_test(["A", "B"], groups, AnalysisUnit.PER_TRANSACTION)
    assert a.p_value == b.p_value and a.statistic == b.statistic


def test_two_groups_equal_tailed_from_the_draws():
    rng = np.random.default_rng(2)
    groups = [rng.lognormal(0, 1, 200), rng.lognormal(0.25, 1.2, 150)]
    t = ln.lognormal_means_test(["A", "B"], groups, AnalysisUnit.PER_TRANSACTION)
    d = t.draws[1] - t.draws[0]
    assert t.p_value == pytest.approx(2 * min(np.mean(d <= 0), np.mean(d >= 0)))
    logs = [np.log(g) for g in groups]
    est = [lg.mean() + lg.var(ddof=1) / 2 for lg in logs]
    assert t.log_means == pytest.approx(est)


def test_per_visitor_adds_the_conversion_share():
    rng = np.random.default_rng(3)
    x = np.where(rng.random(5000) < 0.05, rng.lognormal(3, 1, 5000), 0.0)
    pos = x[x > 0]
    est, var, t = ln._draws(np.random.default_rng(0), x, AnalysisUnit.PER_VISITOR)
    lg = np.log(pos)
    p = pos.size / x.size
    assert est == pytest.approx(np.log(p) + lg.mean() + lg.var(ddof=1) / 2)
    # spread of the draws: Var(T) for the lognormal part plus (1 - p) / (n p)
    _, var0, t0 = ln._draws(np.random.default_rng(0), pos, AnalysisUnit.PER_TRANSACTION)
    assert t.var() == pytest.approx(t0.var() + (1 - p) / (x.size * p), rel=0.03)
    # the metric of the overall test: s^2 / k + s^4 / (2 (k - 1)), plus Var(log p) per visitor
    s2, k = lg.var(ddof=1), pos.size
    assert var0 == pytest.approx(s2 / k + s2 * s2 / (2 * (k - 1)), rel=1e-12)
    assert var == pytest.approx(var0 + (1 - p) / (x.size * p), rel=1e-12)
    assert t0.var() == pytest.approx(var0, rel=0.05)  # the draws' spread at this size


def test_overall_test_does_not_depend_on_the_group_order():
    """The ellipse p-value is invariant to the reference group; only the draws' order differs."""
    rng = np.random.default_rng(4)
    groups = [rng.lognormal(0, 1, 150), rng.lognormal(0.2, 1, 150), rng.lognormal(0.1, 0.8, 200)]
    a = ln.lognormal_means_test(["A", "B", "C"], groups, AnalysisUnit.PER_TRANSACTION)
    b = ln.lognormal_means_test(["C", "A", "B"], [groups[2], groups[0], groups[1]], AnalysisUnit.PER_TRANSACTION)
    assert a.p_value == pytest.approx(b.p_value, abs=0.01)
    # with the same draws and variances reordered, exactly the same
    order = [2, 0, 1]
    d, v = a.draws[order], a.variances[order]
    diff = (d[1:] - d[0]).T
    c = diff.mean(0)
    inv = np.linalg.inv(np.diag(v[1:]) + v[0])
    q = np.einsum("ij,jk,ik->i", diff - c, inv, diff - c)
    assert np.mean(q >= c @ inv @ c) == pytest.approx(a.p_value, abs=1e-12)


def test_overall_test_is_stable_with_few_values():
    """
    Seven values an arm: the metric is not estimated from the draws, whose s^2 / (2 U) term has no
    fourth moment below ten values, so other seeds move the p-value by Monte Carlo error only.
    """
    rng = np.random.default_rng(6)
    groups = [rng.lognormal(0, 1.5, 7), rng.lognormal(0, 1.5, 7), rng.lognormal(0, 1.5, 200)]
    ps = []
    for seed in range(5):
        old, ln.SEED = ln.SEED, seed
        try:
            ps.append(ln.lognormal_means_test(["A", "B", "C"], groups,
                                              AnalysisUnit.PER_TRANSACTION).p_value)
        finally:
            ln.SEED = old
    assert max(ps) - min(ps) < 0.02


def test_posthoc_interval_agrees_with_its_test():
    rng = np.random.default_rng(5)
    groups = [rng.lognormal(0, 1, 300), rng.lognormal(0.0, 1, 300), rng.lognormal(0.5, 1, 300)]
    t = ln.lognormal_means_test(["C", "S", "L"], groups, AnalysisUnit.PER_TRANSACTION)
    rows = {r.group_a: r for r in ln.lognormal_vs_control(t, "C", alpha=0.05)}
    for r in rows.values():
        assert r.adjustment == "bonferroni"
        assert (r.ci_low > 0 or r.ci_high < 0) == r.is_significant
        assert r.ci_low < r.mean_diff < r.ci_high
    assert rows["L"].is_significant is True
    assert rows["L"].statistic == pytest.approx(t.log_means[2] - t.log_means[0])


def test_check_passes_lognormal_and_rejects_other_tails():
    rng = np.random.default_rng(6)
    assert looks_lognormal([rng.lognormal(0, 1, 400), rng.lognormal(0, 1.5, 400)])
    pareto = (1 - rng.random(400)) ** -0.4 - 1  # generalized Pareto, shape 0.4
    assert not looks_lognormal([rng.lognormal(0, 1, 400), pareto])
    assert not looks_lognormal([rng.lognormal(0, 1, 7), rng.lognormal(0, 1, 400)])  # too few
    assert not looks_lognormal([np.r_[rng.lognormal(0, 1, 400), -1.0], rng.lognormal(0, 1, 400)])


def test_check_level_holds_five_percent_over_all_groups():
    assert ln.check_level(1) == pytest.approx(0.05)
    for groups in (2, 3, 4, 8):
        assert 1 - (1 - ln.check_level(groups)) ** groups == pytest.approx(0.05)
    # One arm's log values reject at 4% (p = 0.040): enough to leave the route at 5% per arm, not at
    # the per-arm level of two arms (2.53%).
    odd = np.random.default_rng(222).lognormal(0, 1, 60)
    assert 0.03 < normaltest(np.log(odd)).pvalue < 0.05
    assert looks_lognormal([np.random.default_rng(1).lognormal(0, 1, 400), odd])


def _frame(groups, kpi="revenue"):
    return pd.DataFrame({
        GROUP_COL: np.concatenate([[k] * len(v) for k, v in groups.items()]),
        kpi: np.concatenate(list(groups.values())),
    })


def test_engine_routes_lognormal_data_to_the_lognormal_test():
    rng = np.random.default_rng(7)
    groups = {"A": rng.lognormal(3, 1, 800), "B": rng.lognormal(3.3, 1, 800), "C": rng.lognormal(3, 1, 800)}
    result = ContinuousMetricEngine.run_comparison_suite(
        _frame(groups), ContinuousMetricConfig(kpi="revenue", control_label="A"),
    )
    assert result.test_name == "Lognormal test of means"
    assert result.test_statistic_name == "D2"
    assert result.is_significant is True
    assert result.posthoc_test_name == "Lognormal test of means vs control (Bonferroni)"
    assert {r.group_a for r in result.posthoc_results} == {"B", "C"}
    assert "'B' has the highest observed mean" in result.conclusion
    assert result.distribution_test_name == "Kruskal-Wallis"


def test_engine_per_visitor_with_zeros():
    rng = np.random.default_rng(8)
    groups = {
        "A": np.where(rng.random(20000) < 0.05, rng.lognormal(3, 1, 20000), 0.0),
        "B": np.where(rng.random(20000) < 0.05, rng.lognormal(3, 1, 20000), 0.0),
    }
    result = ContinuousMetricEngine.run_comparison_suite(
        _frame(groups), ContinuousMetricConfig(kpi="revenue", unit=AnalysisUnit.PER_VISITOR),
    )
    assert result.test_name == "Lognormal test of means"
    assert result.two_part is not None
    assert 0.0 <= result.p_value <= 1.0


def test_engine_keeps_welch_for_heavy_tails_that_are_not_lognormal():
    rng = np.random.default_rng(9)
    groups = {"A": (1 - rng.random(800)) ** -0.4 - 1, "B": (1 - rng.random(800)) ** -0.4 - 1}
    result = ContinuousMetricEngine.run_comparison_suite(
        _frame(groups), ContinuousMetricConfig(kpi="revenue"),
    )
    assert result.test_name == "Welch's ANOVA"


def test_mean_comparisons_from_the_draws():
    rng = np.random.default_rng(10)
    groups = {"A": rng.lognormal(3, 1, 600), "B": rng.lognormal(3.2, 1, 600)}
    result = ContinuousMetricEngine.run_comparison_suite(
        _frame(groups), ContinuousMetricConfig(kpi="revenue", control_label="A"),
    )
    assert result.test_name == "Lognormal test of means"
    (row,) = result.mean_comparisons
    assert (row.variant, row.control, row.method, row.confidence_level) == ("B", "A", "lognormal", 0.95)
    assert row.ci_low < row.mean_diff < row.ci_high
    assert row.ratio_ci_low < row.ratio < row.ratio_ci_high
    assert row.ratio == pytest.approx(row.mean_variant / row.mean_control)
    # the difference interval excludes 0 exactly when the ratio interval excludes 1,
    # and both agree with the two-sided test
    assert (row.ci_low > 0) == (row.ratio_ci_low > 1)
    assert ((row.ci_low > 0) or (row.ci_high < 0)) == result.is_significant
    # round trip through JSON
    again = type(result).model_validate_json(result.model_dump_json())
    assert again.mean_comparisons == result.mean_comparisons


def test_no_mean_comparisons_without_a_control_or_off_the_route():
    rng = np.random.default_rng(11)
    groups = {"A": rng.lognormal(3, 1, 600), "B": rng.lognormal(3, 1, 600)}
    result = ContinuousMetricEngine.run_comparison_suite(_frame(groups), ContinuousMetricConfig(kpi="revenue"))
    assert result.test_name == "Lognormal test of means"
    assert result.mean_comparisons is None
    normal = {"A": rng.normal(50, 5, 600), "B": rng.normal(50, 5, 600)}
    result = ContinuousMetricEngine.run_comparison_suite(
        _frame(normal), ContinuousMetricConfig(kpi="revenue", control_label="A"),
    )
    assert result.mean_comparisons is None


def test_business_case_uses_the_lognormal_interval():
    rng = np.random.default_rng(12)
    groups = {
        "A": np.where(rng.random(20000) < 0.05, rng.lognormal(3, 1, 20000), 0.0),
        "B": np.where(rng.random(20000) < 0.05, rng.lognormal(3.2, 1, 20000), 0.0),
    }
    result = ContinuousMetricEngine.run_comparison_suite(
        _frame(groups),
        ContinuousMetricConfig(kpi="revenue", unit=AnalysisUnit.PER_VISITOR, control_label="A"),
    )
    assert result.test_name == "Lognormal test of means"
    stats_ = {r[GROUP_COL]: r for r in result.summary_stats}
    kwargs = dict(group_stats=stats_, control_label="A", unit=AnalysisUnit.PER_VISITOR,
                  daily_visitors=1000, projection_period=10)
    (delta,) = ContinuousMetricEngine.run_business_case(**kwargs)
    (gv,) = ContinuousMetricEngine.run_business_case(**kwargs, mean_comparisons=result.mean_comparisons)
    row = result.mean_comparisons[0]
    assert delta["interval_method"] == "delta" and gv["interval_method"] == "lognormal"
    assert gv["ci_low"] == pytest.approx(row.ci_low * 1000 * 10)
    assert gv["ci_high"] == pytest.approx(row.ci_high * 1000 * 10)
    assert gv["point_estimate"] == pytest.approx(row.mean_diff * 1000 * 10)
    with pytest.raises(ValueError, match="per visitor"):
        ContinuousMetricEngine.run_business_case(
            **{**kwargs, "unit": AnalysisUnit.PER_TRANSACTION},
            visitor_counts={"A": 20000, "B": 20000}, mean_comparisons=result.mean_comparisons,
        )
    with pytest.raises(ValueError, match="1 - alpha"):
        ContinuousMetricEngine.run_business_case(**kwargs, alpha=0.1, mean_comparisons=result.mean_comparisons)
