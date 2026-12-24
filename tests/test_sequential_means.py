"""
Sequential tests of a mean or ratio metric from cumulative sums (roadmap B2,
docs/dev/derivations/sequential-means.md): SequentialEngine.process_mean_trajectory and
GSDEngine.process_mean_trajectory.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

from foe.core.models import (
    GroupSequentialMeanTrajectory,
    MetricKind,
    RiskFlag,
    SequentialMeanTrajectory,
)
from foe.schemas import from_json, to_json
from foe.sequential import GSDEngine, SequentialEngine
from foe.sequential import TestType as SequentialTestType
from foe.stats.group_sequential import boundaries, obrien_fleming_spent
from foe.stats.mixture_sequential import mixture_intervals_plugin, mixture_llr
from foe.stats.ratio import fieller_interval

ALPHA, BETA = 0.05, 0.2


def _values(rng, n, mean=1.0, sigma=1.0, share=0.05):
    """Per-visitor revenue: a share of buyers with lognormal spend of the given mean."""
    buy = rng.random(n) < share
    return np.where(buy, mean * rng.lognormal(-0.5 * sigma * sigma, sigma, n), 0.0)


def _frame(arms, days, daily, rng, ratio=False):
    """Cumulative sums per arm and day from simulated units; each unit belongs to one day.
    ``arms`` maps a label to (spend scale, visitors a day as a share of ``daily``)."""
    rows, raw = [], {}
    for label, (scale, share) in arms.items():
        n_day = max(2, round(daily * share))
        y = [_values(rng, n_day, mean=scale) for _ in range(days)]
        x = [rng.integers(1, 4, n_day).astype(float) for _ in range(days)]
        raw[label] = (y, x)
        for d in range(days):
            yy, xx = np.concatenate(y[: d + 1]), np.concatenate(x[: d + 1])
            row = dict(measurement_date=d, variant_name=label, units=yy.size, sum=yy.sum(),
                       sum_sq=(yy * yy).sum())
            if ratio:
                yr = yy + xx  # a positive numerator per order count
                row.update(sum=yr.sum(), sum_sq=(yr * yr).sum(), sum_denominator=xx.sum(),
                           sum_denominator_sq=(xx * xx).sum(), sum_cross=(yr * xx).sum())
            rows.append(row)
    return pd.DataFrame(rows), raw


@pytest.fixture
def revenue():
    rng = np.random.default_rng(20261223)
    df, raw = _frame({"Control": (1.0, 1.0), "B": (1.2, 1.0)}, 12, 3000, rng)
    return df, raw


def _sums_row(date, label, n, mean, sd):
    return dict(measurement_date=date, variant_name=label, units=n, sum=n * mean,
                sum_sq=(n - 1) * sd * sd + n * mean * mean)


# ------------------------------------------------------------------ statistic and interval


def test_welch_variance_and_llr_from_the_raw_values(revenue):
    df, raw = revenue
    (t,) = SequentialEngine().process_mean_trajectory(df, mde=0.01, alpha=ALPHA, beta=BETA)
    for i, look in enumerate(t.looks):
        b = np.concatenate(raw["B"][0][: i + 1])
        c = np.concatenate(raw["Control"][0][: i + 1])
        v = b.var(ddof=1) / b.size + c.var(ddof=1) / c.size
        assert look.estimate == pytest.approx(b.mean(), rel=1e-12)
        assert look.observed_diff == pytest.approx(b.mean() - c.mean(), rel=1e-10)
        assert look.variance == pytest.approx(v, rel=1e-9)
        tau = 0.01 ** 2
        llr = 0.5 * (math.log(v / (v + tau)) + look.observed_diff ** 2 / v * tau / (v + tau))
        assert look.llr == pytest.approx(llr, rel=1e-9, abs=1e-12)
    s = t.analysis_settings
    assert (s.tau, s.mde, s.metric_kind) == (pytest.approx(1e-4), 0.01, MetricKind.MEAN)
    assert t.control_name == "Control" and t.risk_flags == []


def test_closed_form_interval_equals_the_inverted_llr():
    rng = np.random.default_rng(7)
    for _ in range(200):
        d, v, tau = rng.normal(0, 0.02), 10 ** rng.uniform(-7, -3), 10 ** rng.uniform(-6, -3)
        bound = math.log(rng.choice([20, 40, 100]))
        (low,), (high,) = mixture_intervals_plugin(d, v, tau, bound)
        f = lambda th: float(mixture_llr(d - th, v, tau)) - bound  # noqa: E731
        width = 2 * math.sqrt(2 * v * (v + tau) / tau * (bound + math.log((v + tau) / v)))
        assert low == pytest.approx(brentq(f, d - width, d), abs=1e-12, rel=1e-10)
        assert high == pytest.approx(brentq(f, d, d + width), abs=1e-12, rel=1e-10)


def test_interval_excludes_zero_exactly_when_the_look_crosses():
    rng = np.random.default_rng(11)
    d = rng.normal(0, 3e-3, 20_000)
    v = np.full_like(d, 1e-6)
    tau, bound = 1e-5, math.log(20)
    low, high = mixture_intervals_plugin(d, v, tau, bound)
    crossed = mixture_llr(d, v, tau) >= bound
    np.testing.assert_array_equal((low > 0) | (high < 0), crossed)
    # Ties: d exactly at an end of the closed form still agree with the LLR.
    half = np.sqrt(2 * 1e-6 * (1e-6 + tau) / tau * (bound + 0.5 * np.log((1e-6 + tau) / 1e-6)))
    for dd in (half, -half, np.nextafter(half, 0), np.nextafter(half, 1)):
        (lo,), (hi,) = mixture_intervals_plugin(dd, 1e-6, tau, bound)
        assert ((lo > 0) or (hi < 0)) == bool(mixture_llr(dd, 1e-6, tau) >= bound)


def test_engine_interval_is_the_running_intersection(revenue):
    df, _ = revenue
    (t,) = SequentialEngine().process_mean_trajectory(df, mde=0.01, alpha=ALPHA, beta=BETA)
    low, high = -math.inf, math.inf
    best = 1.0
    for look in t.looks:
        (lo,), (hi,) = mixture_intervals_plugin(look.observed_diff, look.variance, 1e-4,
                                                look.upper_bound)
        low, high = max(low, lo), min(high, hi)
        assert low <= high
        assert (look.ci_diff_low, look.ci_diff_high) == (low, high)
        best = min(best, math.exp(-look.llr))
        assert look.always_valid_p_value == pytest.approx(min(1.0, best), rel=1e-12)
        ever = look.always_valid_p_value <= ALPHA
        assert ever == (look.ci_diff_low > 0 or look.ci_diff_high < 0)


def test_worked_example_of_the_note():
    """Section 7.6: 200,000 visitors an arm, means 0.0500 and 0.0575, sds 0.70 and 0.72."""
    df = pd.DataFrame([_sums_row(0, "Control", 200_000, 0.05, 0.70),
                       _sums_row(0, "B", 200_000, 0.0575, 0.72)])
    (t,) = SequentialEngine().process_mean_trajectory(df, mde=0.005, alpha=ALPHA, beta=BETA)
    look = t.final
    assert look.variance == pytest.approx(5.042e-6, rel=1e-4)
    assert look.observed_diff / math.sqrt(look.variance) == pytest.approx(3.34, abs=5e-3)
    assert look.llr == pytest.approx(3.750, abs=5e-4)
    assert look.status == "winner"
    assert look.always_valid_p_value == pytest.approx(0.0235, abs=5e-5)
    assert look.ci_diff_low == pytest.approx(0.00064, abs=5e-6)
    assert look.ci_diff_high == pytest.approx(0.01436, abs=5e-6)

    first = [_sums_row(0, "Control", 100_000, 0.05, 0.70), _sums_row(0, "B", 100_000, 0.05, 0.72)]
    df = pd.DataFrame(first + [dict(r, measurement_date=1) for r in df.to_dict("records")])
    (g,) = GSDEngine().process_mean_trajectory(df, alpha=ALPHA, max_units=800_000)
    one, two = g.looks
    assert one.z_bound == pytest.approx(4.333, abs=5e-4)
    assert two.z_bound == pytest.approx(2.963, abs=5e-4)
    assert two.alpha_spent == pytest.approx(0.0031, abs=5e-5)
    assert (one.status, two.status) == ("continue", "significant")
    assert two.ci_diff_low == pytest.approx(0.00085, abs=5e-6)
    assert two.ci_diff_high == pytest.approx(0.01415, abs=5e-6)


# ------------------------------------------------------------------ ratio and mean


def test_a_ratio_with_denominator_one_is_the_mean(revenue):
    df, _ = revenue
    as_ratio = df.assign(sum_denominator=df["units"], sum_denominator_sq=df["units"],
                         sum_cross=df["sum"])
    for run in (
        lambda d: SequentialEngine().process_mean_trajectory(d, mde=0.01, alpha=ALPHA, beta=BETA),
        lambda d: GSDEngine().process_mean_trajectory(d, alpha=ALPHA, max_units=72_000),
    ):
        (mean,), (ratio,) = run(df), run(as_ratio)
        assert ratio.analysis_settings.metric_kind == MetricKind.RATIO
        a, b = mean.to_arrays(), ratio.to_arrays()
        for key in ("estimate", "observed_diff", "variance", "ci_diff_low", "ci_diff_high"):
            np.testing.assert_allclose(a[key], b[key], rtol=1e-9)
        np.testing.assert_array_equal(a["status"], b["status"])


def test_ratio_variance_is_the_delta_method():
    rng = np.random.default_rng(5)
    df, raw = _frame({"Control": (1.0, 1.0), "B": (1.0, 0.5)}, 6, 400, rng, ratio=True)
    (t,) = SequentialEngine().process_mean_trajectory(df, mde=0.05, alpha=ALPHA, beta=BETA)
    look = t.final
    var = []
    for label in ("B", "Control"):
        y, x = (np.concatenate(v) for v in raw[label])
        y = y + x
        r = y.sum() / x.sum()
        var.append(((y - r * x) ** 2).sum() / ((y.size - 1) * y.size * x.mean() ** 2))
        assert (look.estimate if label == "B" else look.control_estimate) == pytest.approx(r)
    assert look.variance == pytest.approx(sum(var), rel=1e-9)


def test_binary_values_give_welch_not_the_pooled_variance():
    """On 0/1 values the mean engine uses s²/n per arm (Welch), so its LLR differs from the
    conversion engine's, which pools the rates under H0."""
    rows, conv = [], []
    for label, n, x in (("Control", 4000, 200), ("B", 1000, 70)):
        rows.append(dict(measurement_date=0, variant_name=label, units=n, sum=x, sum_sq=x))
        conv.append(dict(measurement_date=0, variant_name=label, visitors=n, conversions=x))
    (m,) = SequentialEngine().process_mean_trajectory(pd.DataFrame(rows), mde=0.01, alpha=ALPHA,
                                                      beta=BETA)
    (c,) = SequentialEngine().process_test_trajectory(pd.DataFrame(conv), SequentialTestType.MULTI_SAMPLE,
                                                      tau=1e-4, alpha=ALPHA, beta=BETA)
    welch = 0.07 * 0.93 / 999 + 0.05 * 0.95 / 3999
    assert m.final.variance == pytest.approx(welch, rel=1e-12)
    assert m.final.observed_diff == pytest.approx(c.final.observed_diff, rel=1e-12)
    assert m.final.llr != pytest.approx(c.final.llr, rel=1e-3)


# ------------------------------------------------------------------ group-sequential


def test_gsd_statistic_boundaries_and_intervals(revenue):
    df, _ = revenue
    (g,) = GSDEngine().process_mean_trajectory(df, alpha=ALPHA, max_units=72_000)
    a = g.to_arrays()
    z = a["observed_diff"] / np.sqrt(a["variance"])
    np.testing.assert_allclose(a["z_score"], z, rtol=1e-12)
    n_v, n_c = a["units"], a["control_units"]
    t = (n_v + n_c) / 72_000
    c = boundaries(n_v * n_c / (n_v + n_c), [2 * obrien_fleming_spent(x, ALPHA / 2) for x in t], 2)
    for i, look in enumerate(g.looks):
        assert look.z_bound == pytest.approx(c[i], rel=1e-9)
        half = look.z_bound * math.sqrt(look.variance)
        assert look.ci_diff_low == pytest.approx(look.observed_diff - half, rel=1e-9)
        assert look.ci_diff_high == pytest.approx(look.observed_diff + half, rel=1e-9)
        fl = fieller_interval(look.estimate, look.control_estimate, _arm_var(df, "B", i),
                              _arm_var(df, "Control", i), 0.0, look.z_bound)
        assert look.ci_relative_low == pytest.approx(fl.low - 1, rel=1e-9)
        assert look.ci_relative_high == pytest.approx(fl.high - 1, rel=1e-9)
        significant = abs(z[i]) >= c[i]
        assert (look.status == "significant") == significant
        assert significant == (look.ci_diff_low > 0 or look.ci_diff_high < 0)
        if significant:
            break
    assert 0 < g.repeated_p_value <= 1


def _arm_var(df, label, i):
    row = df[(df["variant_name"] == label) & (df["measurement_date"] == i)].iloc[0]
    n = row["units"]
    return (row["sum_sq"] - row["sum"] ** 2 / n) / (n - 1) / n


@pytest.mark.parametrize("alternative", ["greater", "less"])
def test_gsd_one_sided_intervals_are_open_on_the_other_side(revenue, alternative):
    df, _ = revenue
    (g,) = GSDEngine().process_mean_trajectory(df, alpha=ALPHA, max_units=72_000,
                                               alternative=alternative)
    for look in g.looks:
        if alternative == "greater":
            assert look.ci_diff_high == math.inf and look.ci_relative_high == math.inf
            assert (look.status == "significant") == (look.ci_diff_low > 0)
        else:
            assert look.ci_diff_low == -math.inf and look.ci_relative_low == -math.inf
            assert (look.status == "significant") == (look.ci_diff_high < 0)


def test_several_challengers_share_the_correction():
    rng = np.random.default_rng(3)
    arms = {"Control": (1.0, 1.0), "B": (1.0, 1.0), "C": (1.1, 1.0)}
    df, _ = _frame(arms, 5, 1000, rng)
    trajs = SequentialEngine().process_mean_trajectory(df, mde=0.01, alpha=ALPHA, beta=BETA)
    assert [t.variant_name for t in trajs] == ["B", "C"]
    assert trajs[0].final.upper_bound == pytest.approx(math.log(2 / ALPHA))
    assert trajs[0].analysis_settings.alpha_per_comparison == pytest.approx(ALPHA / 2)
    with pytest.raises(ValueError, match="num_variants"):
        SequentialEngine().process_mean_trajectory(df, mde=0.01, alpha=ALPHA, beta=BETA,
                                                   num_variants=1)
    gsd = GSDEngine().process_mean_trajectory(df, alpha=ALPHA, max_units=20_000)
    assert gsd[0].analysis_settings.alpha_per_comparison == pytest.approx(1 - 0.95 ** 0.5)


# ------------------------------------------------------------------ edge cases (note section 8)


def test_looks_without_variance():
    rows = [
        dict(measurement_date=0, variant_name="Control", units=1, sum=0.0, sum_sq=0.0),
        dict(measurement_date=0, variant_name="B", units=1, sum=2.0, sum_sq=4.0),
        dict(measurement_date=1, variant_name="Control", units=50, sum=0.0, sum_sq=0.0),
        dict(measurement_date=1, variant_name="B", units=50, sum=0.0, sum_sq=0.0),
    ]
    (t,) = SequentialEngine().process_mean_trajectory(pd.DataFrame(rows), mde=1.0, alpha=ALPHA,
                                                      beta=BETA)
    first, second = t.looks
    assert first.variance is None and first.observed_diff == 2.0
    assert second.variance == 0.0
    for look in t.looks:
        assert look.llr == 0.0 and look.status == "continue"
        assert (look.ci_diff_low, look.ci_diff_high) == (-math.inf, math.inf)
    assert t.risk_flags == [RiskFlag.INSUFFICIENT_VARIANCE]
    (g,) = GSDEngine().process_mean_trajectory(pd.DataFrame(rows), alpha=ALPHA, max_units=100)
    assert [look.z_score for look in g.looks] == [0.0, 0.0]
    assert g.risk_flags == [RiskFlag.INSUFFICIENT_VARIANCE]
    assert (g.final.ci_diff_low, g.final.ci_relative_high) == (-math.inf, math.inf)


def test_zero_variance_in_one_arm_uses_the_other():
    df = pd.DataFrame([
        dict(measurement_date=0, variant_name="Control", units=10, sum=0.0, sum_sq=0.0),
        dict(measurement_date=0, variant_name="B", units=10, sum=10.0, sum_sq=30.0),
    ])
    (t,) = SequentialEngine().process_mean_trajectory(df, mde=1.0, alpha=ALPHA, beta=BETA)
    assert t.final.variance == pytest.approx((30 - 10) / 9 / 10)
    assert t.risk_flags == []


def test_ratio_without_orders_has_no_estimate():
    df = pd.DataFrame([
        dict(measurement_date=0, variant_name="Control", units=5, sum=0.0, sum_sq=0.0,
             sum_denominator=0.0, sum_denominator_sq=0.0, sum_cross=0.0),
        dict(measurement_date=0, variant_name="B", units=5, sum=50.0, sum_sq=600.0,
             sum_denominator=6.0, sum_denominator_sq=8.0, sum_cross=65.0),
    ])
    (t,) = SequentialEngine().process_mean_trajectory(df, mde=1.0, alpha=ALPHA, beta=BETA)
    assert t.final.control_estimate is None and t.final.variance is None
    assert t.final.observed_diff == 0.0 and t.final.llr == 0.0


def test_a_control_date_not_reached_yet_repeats_its_sums():
    df = pd.DataFrame([
        _sums_row(0, "Control", 100, 1.0, 2.0), _sums_row(0, "B", 100, 1.0, 2.0),
        _sums_row(1, "B", 200, 1.1, 2.0),
    ])
    (t,) = SequentialEngine().process_mean_trajectory(df, mde=0.5, alpha=ALPHA, beta=BETA)
    assert [look.control_units for look in t.looks] == [100, 100]


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda d: d.drop(columns="sum_sq"), "lacks the columns"),
        (lambda d: d.assign(sum_denominator=1.0), "needs all of"),
        (lambda d: d.assign(units=d["units"] + 0.5), "whole numbers"),
        (lambda d: d.assign(units=d["units"][::-1].to_numpy()), "decrease"),
        (lambda d: d[d["variant_name"] != "Control"], "Control"),
        (lambda d: d[d["variant_name"] == "Control"], "no challenger"),
    ],
)
def test_invalid_input_is_refused(revenue, change, match):
    df, _ = revenue
    with pytest.raises(ValueError, match=match):
        SequentialEngine().process_mean_trajectory(change(df), mde=0.01, alpha=ALPHA, beta=BETA)
    with pytest.raises(ValueError, match=match):
        GSDEngine().process_mean_trajectory(change(df), alpha=ALPHA, max_units=72_000)


def test_invalid_settings_are_refused(revenue):
    df, _ = revenue
    for mde in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match="mde"):
            SequentialEngine().process_mean_trajectory(df, mde=mde, alpha=ALPHA, beta=BETA)
    with pytest.raises(ValueError, match="max_units"):
        GSDEngine().process_mean_trajectory(df, alpha=ALPHA, max_units=0)


# ------------------------------------------------------------------ settings and output


def test_cap_reached_on_the_challenger_units(revenue):
    df, _ = revenue
    (t,) = SequentialEngine().process_mean_trajectory(df, mde=0.5, alpha=ALPHA, beta=0.001,
                                                      max_units=30_000)
    statuses = [(look.units >= 30_000, look.status) for look in t.looks]
    assert all(s == "cap_reached" for capped, s in statuses if capped)
    assert t.analysis_settings.max_visitors == 30_000


def test_input_hash_follows_the_sums_not_the_labels(revenue):
    df, _ = revenue
    run = lambda d, c="Control": SequentialEngine().process_mean_trajectory(  # noqa: E731
        d, mde=0.01, alpha=ALPHA, beta=BETA, control_group_name=c)
    base = run(df)[0].analysis_settings.input_hash
    renamed = df.replace({"Control": "A", "B": "Z"})
    assert run(renamed, "A")[0].analysis_settings.input_hash == base
    changed = df.assign(sum_sq=df["sum_sq"] * 1.01)
    assert run(changed)[0].analysis_settings.input_hash != base


def test_json_round_trip_keeps_infinite_ends():
    df = pd.DataFrame([
        dict(measurement_date="2026-01-01", variant_name="Control", units=1, sum=0.0, sum_sq=0.0),
        dict(measurement_date="2026-01-01", variant_name="B", units=1, sum=1.0, sum_sq=1.0),
    ])
    (t,) = SequentialEngine().process_mean_trajectory(df, mde=1.0, alpha=ALPHA, beta=BETA)
    back = from_json("SequentialMeanTrajectory", to_json(t))
    assert isinstance(back, SequentialMeanTrajectory)
    assert back.final.ci_diff_high == math.inf and back.final.variance is None
    (g,) = GSDEngine().process_mean_trajectory(df, alpha=ALPHA, max_units=10)
    assert isinstance(from_json("GroupSequentialMeanTrajectory", to_json(g)),
                      GroupSequentialMeanTrajectory)
