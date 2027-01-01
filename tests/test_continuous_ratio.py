"""Ratio metrics with the delta method (roadmap B1): primitive, engine route and sums route."""

import math

import numpy as np
import pandas as pd
import pytest

from foe.continuous import ContinuousMetricEngine
from foe.core.models import (
    AnalysisUnit,
    ContinuousApproach,
    ContinuousMetricConfig,
    ContinuousMetricResult,
    RatioSums,
    RiskFlag,
)
from foe.stats.distributions import norm
from foe.stats.ratio_metric import compare_ratios, ratio_estimate

ARM = "experience_variant_label"


def orders_frame(seed=0, arms=("A", "B"), users=200, non_buyers=50, lift=None):
    """One row per order; non-buyers get one NULL row, as the export's LEFT JOIN gives."""
    rng = np.random.default_rng(seed)
    lift = lift or {}
    rows = []
    for arm in arms:
        for u in range(users):
            k = rng.poisson(1.5) + 1
            m = rng.lognormal(3.0, 0.6) * lift.get(arm, 1.0)
            rows += [(arm, f"{arm}-{u}", m * rng.lognormal(0.0, 0.3)) for _ in range(k)]
        rows += [(arm, f"{arm}-n{u}", np.nan) for u in range(non_buyers)]
    return pd.DataFrame(rows, columns=[ARM, "uid", "revenue"])


def per_unit(df, arm):
    g = df[(df[ARM] == arm) & df["revenue"].notna()].groupby("uid")["revenue"]
    return g.sum().to_numpy(), g.count().to_numpy().astype(float)


def sums_of(df, arm):
    s, n = per_unit(df, arm)
    return RatioSums(
        label=arm, units=len(s), sum_numerator=s.sum(), sum_denominator=n.sum(),
        sum_numerator_sq=(s * s).sum(), sum_denominator_sq=(n * n).sum(),
        sum_cross=(s * n).sum(),
    )


def run(df, **kw):
    return ContinuousMetricEngine.run_comparison_suite(
        df, ContinuousMetricConfig(kpi="revenue", **kw)
    )


# --------------------------------------------------------------------------- primitive


def test_variance_is_eq6_written_out():
    rng = np.random.default_rng(1)
    s = rng.gamma(2.0, 10.0, 40)
    n = rng.integers(1, 5, 40).astype(float)
    k = len(s)
    r = s.sum() / n.sum()
    expected = ((s - r * n) ** 2).sum() / ((k - 1) * k * n.mean() ** 2)
    est = ratio_estimate(k, s.sum(), n.sum(), (s * s).sum(),
                         (n * n).sum(), (s * n).sum())
    assert est.ratio == pytest.approx(r, rel=1e-12)
    assert est.variance == pytest.approx(expected, rel=1e-10)


def test_variance_equals_cluster_robust_se_of_the_mean_regression():
    # The ratio of totals is the weighted mean of the order values; its cluster-robust
    # (CR1 without the small-sample factor on n) variance is sum d^2 / (sum N)^2 * K/(K-1).
    rng = np.random.default_rng(2)
    s = rng.gamma(2.0, 10.0, 25)
    n = rng.integers(1, 4, 25).astype(float)
    r = s.sum() / n.sum()
    d = s - r * n
    k = len(s)
    cr = (d ** 2).sum() / n.sum() ** 2 * k / (k - 1)
    est = ratio_estimate(k, s.sum(), n.sum(), (s * s).sum(),
                         (n * n).sum(), (s * n).sum())
    assert est.variance == pytest.approx(cr, rel=1e-10)


def test_one_order_per_unit_gives_the_variance_of_the_mean():
    x = np.array([3.0, 5.0, 9.0, 1.0, 7.0])
    est = ratio_estimate(5, x.sum(), 5.0, (x * x).sum(), 5.0, x.sum())
    assert est.variance == pytest.approx(x.var(ddof=1) / 5)


def test_estimate_refuses_too_few_units_and_no_orders():
    with pytest.raises(ValueError, match="at least 2 units"):
        ratio_estimate(1, 1.0, 1.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="positive"):
        ratio_estimate(3, 1.0, 0.0, 1.0, 0.0, 0.0)


def test_compare_ratios_z_interval_and_fieller():
    a = ratio_estimate(50, 1100.0, 100.0, 30000.0, 250.0, 2600.0)
    b = ratio_estimate(50, 1000.0, 100.0, 26000.0, 250.0, 2400.0)
    c = compare_ratios(a, b, alpha=0.05)
    se = math.sqrt(a.variance + b.variance)
    assert c.z == pytest.approx((a.ratio - b.ratio) / se)
    assert c.p_value == pytest.approx(2 * norm.sf(abs(c.z)))
    zc = norm.ppf(0.975)
    assert c.ci_difference == pytest.approx(
        (c.difference - zc * se, c.difference + zc * se))
    lo, hi = c.ci_ratio.low, c.ci_ratio.high
    # Fieller's limits solve (a - rho b)^2 = z^2 (va + rho^2 vb).
    for rho in (lo, hi):
        lhs = (a.ratio - rho * b.ratio) ** 2
        assert lhs == pytest.approx(
            zc ** 2 * (a.variance + rho ** 2 * b.variance), rel=1e-9)
    assert lo < c.ratio < hi


def test_compare_ratios_without_variance_is_not_informative():
    a = ratio_estimate(4, 40.0, 4.0, 400.0, 4.0, 40.0)
    b = ratio_estimate(4, 80.0, 4.0, 1600.0, 4.0, 80.0)
    c = compare_ratios(a, b)
    assert a.variance == 0 and b.variance == 0
    assert c.z is None and c.p_value == 1.0


# --------------------------------------------------------------------------- engine route


def test_engine_uses_the_delta_method_with_a_unit_column():
    df = orders_frame()
    r = run(df, unit_col="uid", control_label="A")
    assert r.test_name == "Delta-method test of ratio of totals"
    assert r.test_statistic_name == "z"
    assert r.unit == AnalysisUnit.PER_TRANSACTION
    assert RiskFlag.ORDERS_NOT_CLUSTERED not in r.risk_flags
    row = r.summary_stats[0]
    s, n = per_unit(df, "A")
    assert row[ARM] == "A" and row["units"] == len(s) and row["orders"] == n.sum()
    assert row["ratio"] == pytest.approx(s.sum() / n.sum())
    (mc,) = r.mean_comparisons
    assert mc.method == "delta" and mc.variant == "B" and mc.control == "A"
    assert (mc.ci_low < 0 < mc.ci_high) == (mc.ratio_ci_low < 1 < mc.ratio_ci_high)


def test_rows_and_sums_give_the_same_result():
    df = orders_frame(seed=3)
    rows = run(df, unit_col="uid", control_label="A")
    sums = ContinuousMetricEngine.ratio_test_from_sums(
        [sums_of(df, "A"), sums_of(df, "B")], kpi="revenue", control_label="A"
    )
    assert sums.p_value == pytest.approx(rows.p_value, rel=1e-9)
    assert sums.test_statistic == pytest.approx(rows.test_statistic, rel=1e-9)
    assert sums.mean_comparisons[0].ratio_ci_high == pytest.approx(
        rows.mean_comparisons[0].ratio_ci_high, rel=1e-9
    )


def test_units_without_orders_change_nothing():
    df = orders_frame(seed=4, non_buyers=0)
    more = orders_frame(seed=4, non_buyers=500)
    a = run(df, unit_col="uid", control_label="A")
    b = run(more, unit_col="uid", control_label="A")
    assert a.p_value == pytest.approx(b.p_value, rel=1e-12)
    assert a.summary_stats == b.summary_stats


def test_two_arms_need_no_control_and_report_no_comparison():
    r = run(orders_frame(seed=5), unit_col="uid")
    assert r.mean_comparisons is None and r.posthoc_results is None
    assert 0.0 <= r.p_value <= 1.0


def test_three_arms_bonferroni_and_global_minimum():
    df = orders_frame(seed=6, arms=("A", "B", "C"), lift={"C": 1.5})
    r = run(df, unit_col="uid", control_label="A")
    rows = {p.group_a: p for p in r.posthoc_results}
    assert set(rows) == {"B", "C"}
    for p in rows.values():
        assert p.adjustment == "bonferroni" and p.group_b == "A"
        assert p.p_adj == pytest.approx(min(1.0, 2 * p.p_value))
        zb = norm.ppf(1 - 0.05 / 4)
        half = (p.ci_high - p.ci_low) / 2
        assert half == pytest.approx(zb * abs(p.mean_diff / p.statistic), rel=1e-9)
    assert r.p_value == pytest.approx(min(p.p_adj for p in rows.values()))
    assert r.is_significant and "'C'" in r.conclusion
    assert len(r.mean_comparisons) == 2


def test_three_arms_without_control_are_refused():
    df = orders_frame(seed=7, arms=("A", "B", "C"))
    with pytest.raises(ValueError, match="control_label"):
        run(df, unit_col="uid")


def test_gamma_approach_also_uses_the_delta_method():
    r = run(orders_frame(seed=8), unit_col="uid", approach=ContinuousApproach.GAMMA_GLM)
    assert r.test_name == "Delta-method test of ratio of totals"
    assert r.approach_used == ContinuousApproach.GAMMA_GLM


def test_a_large_lift_is_found():
    r = run(orders_frame(seed=9, lift={"B": 1.6}), unit_col="uid", control_label="A")
    assert r.is_significant and r.mean_comparisons[0].ratio_ci_low > 1


def test_unit_ids_enter_the_input_hash_and_settings():
    df = orders_frame(seed=10)
    with_units = run(df, unit_col="uid")
    regrouped = df.assign(uid=df[ARM] + "-x" + (df.index % 7).astype(str))
    other = run(regrouped, unit_col="uid")
    assert with_units.analysis_settings.unit_col == "uid"
    assert with_units.analysis_settings.input_hash != other.analysis_settings.input_hash
    assert run(df).analysis_settings.unit_col is None


def test_json_round_trip_with_unbounded_ratio_interval():
    # A control whose ratio is not distinguishable from 0 makes Fieller's set the line.
    sums = [
        RatioSums(label="A", units=3, sum_numerator=1.0, sum_denominator=3.0,
                  sum_numerator_sq=101.0, sum_denominator_sq=3.0, sum_cross=1.0),
        RatioSums(label="B", units=3, sum_numerator=30.0, sum_denominator=3.0,
                  sum_numerator_sq=320.0, sum_denominator_sq=3.0, sum_cross=30.0),
    ]
    r = ContinuousMetricEngine.ratio_test_from_sums(sums, control_label="A")
    assert RiskFlag.RELATIVE_INTERVAL_UNBOUNDED in r.risk_flags
    assert math.isinf(r.mean_comparisons[0].ratio_ci_high)
    assert ContinuousMetricResult.model_validate_json(r.model_dump_json()) == r


def test_peeking_flag_on_both_routes():
    df = orders_frame(seed=11)
    r = ContinuousMetricEngine.run_comparison_suite(
        df, ContinuousMetricConfig(kpi="revenue", unit_col="uid"), look_id="w1"
    )
    assert RiskFlag.FIXED_HORIZON_PEEKING in r.risk_flags
    s = ContinuousMetricEngine.ratio_test_from_sums(
        [sums_of(df, "A"), sums_of(df, "B")], look_id="w1"
    )
    assert RiskFlag.FIXED_HORIZON_PEEKING in s.risk_flags
    assert s.analysis_settings.look_id == "w1"


def test_zero_variance_raises_insufficient_variance():
    df = pd.DataFrame({
        ARM: ["A"] * 4 + ["B"] * 4,
        "uid": ["a1", "a1", "a2", "a2", "b1", "b2", "b2", "b3"],
        "revenue": [10.0] * 4 + [20.0] * 4,
    })
    r = run(df, unit_col="uid")
    assert RiskFlag.INSUFFICIENT_VARIANCE in r.risk_flags
    assert r.p_value == 1.0 and not r.is_significant


# --------------------------------------------------------------------------- refusals


@pytest.mark.parametrize("unit", list(AnalysisUnit))
def test_unit_in_two_arms_is_refused(unit):
    df = orders_frame(seed=12)
    df.loc[df.index[-1], "uid"] = "A-0"
    df.loc[df.index[-2], "uid"] = "A-1"
    with pytest.raises(ValueError, match="2 unit\\(s\\) .* more than one variant"):
        run(df, unit_col="uid", unit=unit)


def test_missing_unit_ids_and_column_are_refused():
    df = orders_frame(seed=13)
    df.loc[df.index[:3], "uid"] = None
    with pytest.raises(ValueError, match="3 row\\(s\\) without a unit id"):
        run(df, unit_col="uid")
    with pytest.raises(ValueError, match="Unit column 'user' is missing"):
        run(df, unit_col="user")
    with pytest.raises(ValueError, match="KPI column 'x' is missing"):
        ContinuousMetricEngine.run_comparison_suite(
            df, ContinuousMetricConfig(kpi="x", unit_col="uid")
        )


def test_fewer_than_two_units_with_orders_is_refused():
    df = pd.DataFrame({
        ARM: ["A", "A", "A", "B", "B"],
        "uid": ["a1", "a1", "a2", "b1", "b1"],
        "revenue": [1.0, 2.0, np.nan, 3.0, 4.0],
    })
    with pytest.raises(ValueError, match="at least 2 units"):
        run(df, unit_col="uid")


def test_sums_route_refuses_bad_arms():
    a = RatioSums(label="A", units=3, sum_numerator=3.0, sum_denominator=3.0,
                  sum_numerator_sq=5.0, sum_denominator_sq=3.0, sum_cross=3.0)
    b = a.model_copy(update={"label": "B"})
    c = a.model_copy(update={"label": "C"})
    with pytest.raises(ValueError, match="at least 2 arms"):
        ContinuousMetricEngine.ratio_test_from_sums([a])
    with pytest.raises(ValueError, match="unique"):
        ContinuousMetricEngine.ratio_test_from_sums([a, a])
    with pytest.raises(ValueError, match="not one of the arms"):
        ContinuousMetricEngine.ratio_test_from_sums([a, b], control_label="Z")
    with pytest.raises(ValueError, match="control_label"):
        ContinuousMetricEngine.ratio_test_from_sums([a, b, c])
    with pytest.raises(ValueError):
        RatioSums(label="A", units=1, sum_numerator=1.0, sum_denominator=1.0,
                  sum_numerator_sq=1.0, sum_denominator_sq=1.0, sum_cross=1.0)


# --------------------------------------------------------------------------- flags and per visitor


def test_orders_not_clustered_only_per_transaction_without_unit_col():
    df = orders_frame(seed=14)
    assert RiskFlag.ORDERS_NOT_CLUSTERED in run(df).risk_flags
    assert RiskFlag.ORDERS_NOT_CLUSTERED not in run(df, unit="per_visitor").risk_flags
    assert RiskFlag.ORDERS_NOT_CLUSTERED not in run(df, unit_col="uid").risk_flags


def test_per_visitor_sums_rows_per_unit_first():
    df = orders_frame(seed=15)
    r = run(df, unit="per_visitor", unit_col="uid")
    per_user = df.assign(revenue=df["revenue"].fillna(0.0)).groupby(
        [ARM, "uid"], as_index=False
    )["revenue"].sum()
    direct = run(per_user, unit="per_visitor")
    assert r.test_name == direct.test_name
    assert r.p_value == pytest.approx(direct.p_value)
    n_combined = len(df) - len(per_user)
    assert any(f"summed {n_combined} row(s)" in w for w in r.warnings)
    counts = {row[ARM]: row["count"] for row in r.summary_stats}
    assert counts == {"A": 250, "B": 250}
    assert r.analysis_settings.input_hash != direct.analysis_settings.input_hash
