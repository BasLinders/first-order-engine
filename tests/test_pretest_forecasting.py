"""
The pre-test forecast's yearly terms, intervals and seed
(docs/dev/design/short-history-forecasts.md, sections 5 and 6).
"""

import json
import logging

import numpy as np
import pandas as pd
import pytest

from foe.pretest.forecasting import TrafficForecastingEngine

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def _history(days, amplitude=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    visitors = 1000 * (1 + amplitude * np.sin(2 * np.pi * t / 365.25))
    return pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=days),
                         "visitors": rng.poisson(visitors).astype(float),
                         "conversions": rng.poisson(visitors * 0.05).astype(float)})


def test_under_a_year_no_yearly_terms_and_a_warning():
    out = TrafficForecastingEngine.run_seasonal_forecast(_history(60), periods=14,
                                                         interval_method="map")
    assert out["yearly_seasonality"] == {"count": False, "value": False}
    assert out["yearly_seasonality_reason"] == {
        "count": "short_history", "value": "short_history"}
    assert len(out["warnings"]) == 1 and "covers 60 days" in out["warnings"][0]
    assert out["interval_method"] == "map" and out["seed"] == 0


def test_from_a_year_on_the_holdout_chooses_per_series():
    out = TrafficForecastingEngine.run_seasonal_forecast(_history(400, amplitude=0.5),
                                                         periods=30, interval_method="map")
    assert out["yearly_seasonality_reason"] == {"count": "holdout", "value": "holdout"}
    assert all(isinstance(v, bool) for v in out["yearly_seasonality"].values())
    assert out["warnings"] == []


@pytest.mark.parametrize("requested", [True, False])
def test_the_caller_chooses(requested):
    out = TrafficForecastingEngine.run_seasonal_forecast(
        _history(60), periods=14, interval_method="map", yearly_seasonality=requested)
    assert out["yearly_seasonality"] == {"count": requested, "value": requested}
    assert out["yearly_seasonality_reason"] == {"count": "caller", "value": "caller"}
    assert len(out["warnings"]) == 1
    assert ("Yearly terms were fitted" in out["warnings"][0]) is requested


def test_posterior_intervals_follow_the_seed_and_the_result_is_json():
    df = _history(30)
    a = TrafficForecastingEngine.run_seasonal_forecast(df, periods=7)
    b = TrafficForecastingEngine.run_seasonal_forecast(df, periods=7, seed=1)
    assert a["interval_method"] == "posterior"
    assert [r["count_lower"] for r in a["forecast"]] != [
        r["count_lower"] for r in b["forecast"]]
    assert json.loads(json.dumps(a)) == a


def test_an_unknown_interval_method_raises():
    with pytest.raises(ValueError):
        TrafficForecastingEngine.run_seasonal_forecast(
            _history(30), interval_method="exact")
