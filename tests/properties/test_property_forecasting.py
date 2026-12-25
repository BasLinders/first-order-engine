"""
Properties of the forecasting engines: ForecastingEngine.fit and
TrafficForecastingEngine.run_seasonal_forecast (roadmap C1.4,
docs/dev/design/property-tests.md sections 3, 6 and 7).

A fit takes under half a second on these histories, so each property runs on two examples.
The point forecast is deterministic and does not depend on row order. The fitter stops at its
own tolerance, so a scale factor that is not a power of two moves the point forecast by up to
about 1% on a short, flat history; a power of two leaves every value it fits on unchanged, and
the scale property uses those. The intervals are drawn from random state seeded by the call's
`seed` (roadmap C1.18, folded into C1.14), and the caller's random state is left as it was.
"""

import logging
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from foe.core.models import ForecastingEngineConfig
from foe.forecasting import ForecastingEngine
from foe.pretest.forecasting import TrafficForecastingEngine

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

CONFIG = ForecastingEngineConfig(
    date_col="date", conversions_col="conversions", periods=30)
FEW = settings(max_examples=2)


def _history(seed, days=60):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"date": pd.date_range("2025-01-01", periods=days),
                         "conversions": 50 + 0.2 * np.arange(days) + rng.normal(0, 3, days)})


def _points(result):
    return result.targets["conversions"].forecast


def _yhat(result):
    return np.array([p.yhat for p in _points(result)])


@FEW
@given(seed=st.integers(0, 2**31), order=st.integers(0, 2**31))
def test_rows_in_another_order_give_the_same_point_forecast(seed, order):
    df = _history(seed)
    a = ForecastingEngine.fit(df, CONFIG)
    b = ForecastingEngine.fit(df.sample(frac=1.0, random_state=order), CONFIG)
    assert np.array_equal(_yhat(a), _yhat(b))


@FEW
@given(seed=st.integers(0, 2**31), c=st.sampled_from([2.0**-10, 0.5, 4.0, 2.0**20]))
def test_the_series_times_c_scales_the_point_forecast(seed, c):
    df = _history(seed)
    a = ForecastingEngine.fit(df, CONFIG)
    b = ForecastingEngine.fit(df.assign(conversions=df["conversions"] * c), CONFIG)
    assert np.allclose(_yhat(a) * c, _yhat(b), rtol=1e-6, atol=0.0)


@FEW
@given(seed=st.integers(0, 2**31), c=st.sampled_from([2.0**-10, 4.0, 2.0**20]))
def test_seasonal_forecast_scales_with_the_series(seed, c):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"ds": pd.date_range("2025-01-01", periods=28),
                       "visitors": 1000 + rng.normal(0, 30, 28),
                       "conversions": 50 + rng.normal(0, 3, 28)})
    a = TrafficForecastingEngine.run_seasonal_forecast(df, periods=14)["forecast"]
    b = TrafficForecastingEngine.run_seasonal_forecast(
        df.assign(visitors=df["visitors"] * c, conversions=df["conversions"] * c),
        periods=14)["forecast"]
    for x, y in zip(a, b):
        assert math.isclose(x["pred_count"] * c, y["pred_count"], rel_tol=1e-6)
        assert math.isclose(x["pred_value"] * c, y["pred_value"], rel_tol=1e-6)


def test_the_same_call_gives_the_same_interval():
    df = _history(0)
    a, b = ForecastingEngine.fit(df, CONFIG), ForecastingEngine.fit(df, CONFIG)
    assert [p.yhat_lower for p in _points(a)] == [p.yhat_lower for p in _points(b)]
    assert a.seed == CONFIG.seed


def test_the_same_seasonal_call_gives_the_same_interval():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"ds": pd.date_range("2025-01-01", periods=28),
                       "visitors": 1000 + rng.normal(0, 30, 28),
                       "conversions": 50 + rng.normal(0, 3, 28)})
    a = TrafficForecastingEngine.run_seasonal_forecast(df, periods=14, seed=3)
    b = TrafficForecastingEngine.run_seasonal_forecast(df, periods=14, seed=3)
    assert a["forecast"] == b["forecast"] and a["seed"] == 3


@pytest.mark.parametrize("method", ["posterior", "map"])
def test_a_fit_leaves_the_callers_random_state_as_it_was(method):
    np.random.seed(12345)
    before = np.random.get_state()
    ForecastingEngine.fit(_history(0), ForecastingEngineConfig(
        date_col="date", conversions_col="conversions", periods=30, interval_method=method))
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(
        before[1], after[1]) and before[2:] == after[2:]


# --------------------------------------------------------------------- #
#  Degenerate inputs (section 6)
# --------------------------------------------------------------------- #

# periods=14 lets the cross-validation run on 60 days (it needs three horizons of history).
CV_CONFIG = ForecastingEngineConfig(
    date_col="date", conversions_col="conversions", periods=14)


@pytest.mark.parametrize("values,config", [
    ([50.0] * 60, CONFIG),                      # a flat series
    ([0.0] * 60, CONFIG),                       # a series of zeros
    ([0.0] * 60, CV_CONFIG),                    # zeros, with cross-validation
    ([0.0] + [50.0] * 59, CV_CONFIG),           # one day without conversions
    ([50.0, 52.0], CONFIG),                     # the shortest history fit accepts
])
def test_degenerate_series_give_a_defined_forecast_or_a_value_error(values, config):
    df = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=len(values)),
                       "conversions": values})
    try:
        result = ForecastingEngine.fit(df, config)
    except ValueError:
        return
    for p in _points(result):
        assert all(math.isfinite(v) for v in (p.yhat, p.yhat_lower, p.yhat_upper))
        assert p.yhat_lower <= p.yhat <= p.yhat_upper


@pytest.mark.parametrize("visitors,conversions", [
    ([1000.0] * 14, [50.0] * 14),   # flat, the shortest history accepted
    ([0.0] * 14, [0.0] * 14),       # zeros
])
def test_degenerate_seasonal_series_give_a_defined_forecast(visitors, conversions):
    df = pd.DataFrame({"ds": pd.date_range("2025-01-01", periods=14), "visitors": visitors,
                       "conversions": conversions})
    result = TrafficForecastingEngine.run_seasonal_forecast(df, periods=7)
    for row in result["forecast"]:
        for key in ("pred_count", "count_lower", "count_upper", "pred_value"):
            assert math.isfinite(row[key]), (key, row)
        assert row["count_lower"] <= row["pred_count"] <= row["count_upper"]
