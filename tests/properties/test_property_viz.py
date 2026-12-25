"""
Properties of VizEngine: every chart's values equal the result fields they are drawn from, and
degenerate results give data without NaN where a value is shown (roadmap C1.4,
docs/dev/design/property-tests.md sections 3 and 6).
"""

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings

from _strategies import counts, labels
from foe import analyze
from foe.analysis import SequentialOptions
from foe.core.models import AlternativeHypothesis, SequentialDataPoint
from foe.interaction import InteractionEngine
from foe.viz import VizEngine


def _numbers(obj):
    """Every number in a nested chart structure."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _numbers(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield float(obj)


def _no_nan(chart):
    assert not any(math.isnan(v) for v in _numbers(chart)), chart


@given(data=counts())
def test_srm_chart_shows_the_counts(data):
    n, _ = data
    expected = [sum(n) / len(n)] * len(n)
    chart = VizEngine.get_srm_viz_data(n, expected)["chart_data"]
    observed = [row["Count"] for row in chart if row["Metric"] == "Observed"]
    assert observed == n
    assert [row["Count"] for row in chart if row["Metric"] == "Expected"] == \
        [round(e) for e in expected]


@given(data=counts())
def test_forest_plot_shows_the_result_fields(data):
    n, x = data
    result = analyze(labels(len(n)), n, x)
    comps = result.comparisons
    chart = VizEngine.get_frequentist_forest_plot(
        [c.variant_label for c in comps], [c.uplift for c in comps],
        [c.ci_relative for c in comps])
    _no_nan(chart)
    for row, c in zip(chart["chart_data"], comps):
        assert row["label"] == c.variant_label and row["mean"] == c.uplift
        if c.ci_relative is None or c.uplift is None:
            assert row["error_minus"] is None and row["error_plus"] is None
            continue
        low, high = c.ci_relative
        assert math.isclose(row["mean"] - row["error_minus"],
                            low, rel_tol=1e-12, abs_tol=1e-15)
        if math.isinf(high):
            assert row["error_plus"] == math.inf
        else:
            assert math.isclose(row["mean"] + row["error_plus"], high, rel_tol=1e-12,
                                abs_tol=1e-15)
        assert row["is_significant"] == (not low <= 0 <= high)


@settings(max_examples=10)
@given(data=counts(min_visitors=20, max_visitors=50_000))
def test_sequential_chart_shows_the_looks(data):
    n, x = data
    names = labels(len(n))
    points = [SequentialDataPoint(date=dt.date(2026, 1, 5) + dt.timedelta(days=d),
                                  variant_name=v, visitors=max(1, m * (d + 1) // 3),
                                  conversions=y * (d + 1) // 3)
              for d in range(3) for v, m, y in zip(names, n, x)]
    result = analyze(names, n, x, method="sequential", looks=points,
                     options=SequentialOptions(tau=0.0001, max_visitors=200_000))
    chart = VizEngine.get_sequential_chart_data(result.comparisons)
    _no_nan(chart)
    for drawn, trajectory in zip(chart["trajectories"], result.comparisons):
        assert drawn["variant"] == trajectory.variant_name
        assert [p["llr"] for p in drawn["data"]] == [
            look.llr for look in trajectory.looks]
        assert [p["visitors"] for p in drawn["data"]] == \
            [look.visitors for look in trajectory.looks]


def test_interaction_forest_plot_shows_the_coefficients():
    rows = [{"t1": a, "t2": b, "visitors": 2000, "conversions": c}
            for (a, b), c in zip([("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")],
                                 [200, 230, 215, 260])]
    terms, _ = InteractionEngine().run_interaction_analysis(
        pd.DataFrame(rows), ["t1", "t2"])
    chart = VizEngine.get_interaction_forest_plot(terms)
    by_label = {row["raw_label"]: row for row in chart["chart_data"]}
    for term in terms:
        if term.raw_term == "Intercept":
            continue
        assert by_label[term.raw_term]["mean_effect"] == term.coefficient


# --------------------------------------------------------------------- #
#  Degenerate results (section 6)
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("n,x", [
    ([1000, 1000], [0, 0]), ([1000, 1000], [0, 10]), ([1000, 1000], [1000, 1000]),
    ([1, 1], [0, 1]), ([10**12, 10**12], [10**10, 10**10]),
])
def test_forest_plot_of_degenerate_results_has_no_nan(n, x):
    comps = analyze(["c", "t"], n, x).comparisons
    chart = VizEngine.get_frequentist_forest_plot(
        [c.variant_label for c in comps], [c.uplift for c in comps],
        [c.ci_relative for c in comps])
    _no_nan(chart)


def test_sequential_chart_of_no_trajectories():
    chart = VizEngine.get_sequential_chart_data([])
    assert chart["trajectories"] == []
    _no_nan(chart)


@pytest.mark.parametrize("std_error", [0.0, float("nan"), float("inf"), -1.0])
def test_z_curve_of_an_undefined_standard_error_is_empty(std_error):
    chart = VizEngine.get_z_distribution_coords(0.01, std_error)
    assert chart["x"] == [] and chart["y"] == []


@pytest.mark.parametrize("control_cr", [0.0, 1.0, 1e-9, 0.999])
def test_power_curve_at_extreme_rates_has_no_nan(control_cr):
    chart = VizEngine.get_power_curve_coords(control_cr, 1000, 0.05,
                                             AlternativeHypothesis.TWO_SIDED)
    _no_nan(chart)


@pytest.mark.parametrize("a,b", [(1.0, 1.0), (0.5, 0.5), (1e6, 1e9), (1.0, 1e9)])
def test_beta_density_has_no_nan(a, b):
    chart = VizEngine.get_bayesian_density_coords(a, b)
    _no_nan(chart)
    assert np.all(np.array(chart["y"]) >= 0)
