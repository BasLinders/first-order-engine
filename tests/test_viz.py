"""VizEngine: chart helpers must accept what the engines actually return."""

import math

import pandas as pd
import pytest

from foe.interaction import InteractionEngine
from foe.sequential import SequentialEngine, TestType
from foe.stats.distributions import norm
from foe.viz import VizEngine


def _interaction_data():
    return pd.DataFrame({
        "t1": list("AABB"), "t2": list("ABAB"),
        "visitors": [25000, 24800, 25100, 24900],
        "conversions": [750, 810, 830, 960],
    })


def _cumulative(days=10, daily_n=1500, rates=(("Control", 0.04), ("B", 0.05))):
    rows = []
    for d in range(1, days + 1):
        for name, cr in rates:
            n = daily_n * d
            rows.append(dict(measurement_date=d, variant_name=name,
                             visitors=n, conversions=int(n * cr)))
    return pd.DataFrame(rows)


# --- Interaction forest plot ------------------------------------------------

def test_forest_plot_takes_interaction_results():
    results, _ = InteractionEngine().run_interaction_analysis(
        _interaction_data(), ["t1", "t2"]
    )
    out = VizEngine.get_interaction_forest_plot(results)

    terms = [r for r in results if r.raw_term != "Intercept"]
    assert len(out["chart_data"]) == len(terms)
    z = norm.ppf(0.975)
    by_label = {p["raw_label"]: p for p in out["chart_data"]}
    for r in terms:
        point = by_label[r.raw_term]
        assert point["mean_effect"] == pytest.approx(r.coefficient)
        assert point["error_minus"] == pytest.approx(z * r.std_err)
        assert point["error_plus"] == pytest.approx(z * r.std_err)
        # The Wald interval and the engine's p-value agree on significance.
        assert point["is_significant"] == r.is_significant


def test_forest_plot_uses_alpha_and_skips_unestimable_terms():
    results, _ = InteractionEngine().run_interaction_analysis(
        _interaction_data(), ["t1", "t2"]
    )
    blank = results[-1].model_copy(update={"coefficient": math.nan,
                                   "std_err": math.nan})
    out = VizEngine.get_interaction_forest_plot(results[:-1] + [blank], alpha=0.10)

    assert blank.raw_term not in {p["raw_label"] for p in out["chart_data"]}
    point = out["chart_data"][0]
    row = next(r for r in results if r.raw_term == point["raw_label"])
    assert point["error_minus"] == pytest.approx(norm.ppf(0.95) * row.std_err)


# --- Sequential chart -------------------------------------------------------

def test_sequential_chart_handles_one_sample_trajectory():
    df = _cumulative(rates=(("B", 0.05),))
    traj = SequentialEngine().process_test_trajectory(
        df, TestType.ONE_SAMPLE, tau=0.005 ** 2, alpha=0.05, beta=0.2,
        baseline_cr=0.04,
    )
    assert traj[0].analysis_settings.max_visitors is None

    out = VizEngine.get_sequential_chart_data(traj)
    assert out["max_visitors"] is None
    record = out["trajectories"][0]["data"][-1]
    assert record["visitors"] == df["visitors"].max()


def test_sequential_chart_multi_sample_reports_cap_and_visitors():
    traj = SequentialEngine().process_test_trajectory(
        _cumulative(), TestType.MULTI_SAMPLE, tau=0.005 ** 2, alpha=0.05,
        beta=0.2, max_visitors=100_000,
    )
    out = VizEngine.get_sequential_chart_data(traj)
    assert out["max_visitors"] == 100_000
    first = out["trajectories"][0]["data"][0]
    assert set(first) == {"date", "llr", "status", "visitors"}
    assert first["status"] == "continue" and first["date"] == 1


def test_sequential_chart_with_no_trajectories():
    assert VizEngine.get_sequential_chart_data([])["trajectories"] == []
