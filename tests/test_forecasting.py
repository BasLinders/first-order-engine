import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from foe.core.models import (
    CustomHoliday,
    ForecastGranularity,
    ForecastingEngineConfig,
    ForecastingResult,
    GrowthMode,
    IntervalMethod,
    SeasonalityMode,
    YearlySeasonalityReason,
)
from foe.forecasting import ForecastingEngine
from foe.forecasting.history import YEAR_DAYS, choose_yearly, covered_days, holdout_length


# --------------------------------------------------------------------- #
#  Fixtures
# --------------------------------------------------------------------- #


def make_daily_df(
    n_days: int = 120,
    start: str = "2023-01-01",
    conversions_col: str = "conversions",
    revenue_col: str = None,
    regressor_col: str = None,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq="D")
    trend = np.arange(n_days) * 0.3
    conversions = 50 + trend + rng.normal(0, 3, n_days)

    data = {"date": dates, conversions_col: conversions}
    if revenue_col:
        data[revenue_col] = conversions * (25 + rng.normal(0, 2, n_days))
    if regressor_col:
        data[regressor_col] = 15 + 5 * \
            np.sin(np.arange(n_days) / 15) + rng.normal(0, 1, n_days)
    return pd.DataFrame(data)


# --------------------------------------------------------------------- #
#  ForecastingEngineConfig validation
# --------------------------------------------------------------------- #


def test_config_requires_at_least_one_target():
    with pytest.raises(ValidationError, match="conversions_col or revenue_col"):
        ForecastingEngineConfig(date_col="date", periods=7)


def test_config_conversions_and_revenue_must_differ():
    with pytest.raises(ValidationError, match="must be different columns"):
        ForecastingEngineConfig(
            date_col="date", conversions_col="kpi", revenue_col="kpi", periods=7
        )


def test_config_logistic_requires_cap():
    with pytest.raises(ValidationError, match="cap is required"):
        ForecastingEngineConfig(
            date_col="date",
            conversions_col="conversions",
            periods=7,
            growth=GrowthMode.LOGISTIC,
        )


def test_config_floor_must_be_less_than_cap():
    with pytest.raises(ValidationError, match="floor"):
        ForecastingEngineConfig(
            date_col="date",
            conversions_col="conversions",
            periods=7,
            growth=GrowthMode.LOGISTIC,
            cap=100.0,
            floor=100.0,
        )


def test_config_valid_defaults():
    config = ForecastingEngineConfig(
        date_col="date", conversions_col="conversions", periods=14
    )
    assert config.granularity == ForecastGranularity.DAILY
    assert config.growth == GrowthMode.LINEAR
    assert config.seasonality_mode == SeasonalityMode.MULTIPLICATIVE
    assert config.holidays == []
    assert config.regressors == []


def test_custom_holiday_window_signs():
    holiday = CustomHoliday(holiday="Park Event", ds="2023-06-01",
                            lower_window=-2, upper_window=1)
    assert holiday.lower_window == -2
    assert holiday.upper_window == 1
    with pytest.raises(ValidationError):
        CustomHoliday(holiday="Bad", ds="2023-06-01", lower_window=1)
    with pytest.raises(ValidationError):
        CustomHoliday(holiday="Bad", ds="2023-06-01", upper_window=-1)


# --------------------------------------------------------------------- #
#  Resampling (pure pandas, no Prophet involved)
# --------------------------------------------------------------------- #


def test_resample_daily_sums_targets_and_averages_regressors():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=3, freq="D"),
            "conversions": [10, 20, 30],
            "price": [5.0, 6.0, 7.0],
        }
    )
    out = ForecastingEngine._resample(
        df, "date", ["conversions"], ["price"], ForecastGranularity.DAILY
    )
    assert list(out["conversions"]) == [10, 20, 30]
    assert list(out["price"]) == [5.0, 6.0, 7.0]
    assert list(out.columns) == ["ds", "conversions", "price"]


def test_resample_weekly_sums_targets():
    # W-MON bins are labeled by their right edge, so a run starting on a
    # Monday still splits unevenly across the first/last bin boundaries;
    # only the total across all bins is guaranteed.
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-02", periods=14, freq="D"),
            "conversions": [1] * 14,
        }
    )
    out = ForecastingEngine._resample(
        df, "date", ["conversions"], [], ForecastGranularity.WEEKLY
    )
    assert out["conversions"].sum() == 14


def test_resample_monthly_sums_targets():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=60, freq="D"),
            "conversions": [2] * 60,
        }
    )
    out = ForecastingEngine._resample(
        df, "date", ["conversions"], [], ForecastGranularity.MONTHLY
    )
    assert len(out) == 3  # Jan, Feb, Mar
    assert out["conversions"].sum() == 120


# --------------------------------------------------------------------- #
#  fit(): input validation
# --------------------------------------------------------------------- #


def test_fit_missing_column_raises():
    df = make_daily_df()
    config = ForecastingEngineConfig(
        date_col="date", conversions_col="does_not_exist", periods=7
    )
    with pytest.raises(ValueError, match="missing required column"):
        ForecastingEngine.fit(df, config)


def test_fit_empty_data_raises():
    df = make_daily_df(n_days=0)
    config = ForecastingEngineConfig(
        date_col="date", conversions_col="conversions", periods=7)
    with pytest.raises(ValueError, match="empty"):
        ForecastingEngine.fit(df, config)


def test_fit_regressor_gap_in_history_raises():
    df = make_daily_df(n_days=30, regressor_col="temp")
    df = df.drop(index=5)  # creates a gap in the daily date index
    config = ForecastingEngineConfig(
        date_col="date",
        conversions_col="conversions",
        periods=5,
        regressors=["temp"],
    )
    with pytest.raises(ValueError, match="missing period"):
        ForecastingEngine.fit(df, config)


# --------------------------------------------------------------------- #
#  fit(): end-to-end (real Prophet fits, kept small for speed)
# --------------------------------------------------------------------- #

# Daily fits with cross-validation use two years of history, so the yearly rule runs its holdout.
# These tests fit at the maximum a posteriori estimate; the posterior intervals have their own
# tests below and in tests/calibration/test_forecast_history.py.
CV_HISTORY_DAYS = 730


def test_fit_conversions_only_returns_forecast():
    df = make_daily_df(n_days=CV_HISTORY_DAYS)
    config = ForecastingEngineConfig(
        date_col="date",
        interval_method="map", conversions_col="conversions", periods=7
    )
    result = ForecastingEngine.fit(df, config)

    assert set(result.targets.keys()) == {"conversions"}
    target = result.targets["conversions"]
    assert len(target.forecast) == CV_HISTORY_DAYS + 7
    assert all(p.yhat_lower <= p.yhat <= p.yhat_upper for p in target.forecast)
    assert "trend" in target.components
    assert target.cv_metrics is not None
    assert target.cv_metrics.horizon_periods == 7
    assert "Cross-validated MAPE" in target.conclusion
    assert result.conclusion


def test_fit_both_targets_are_independent_models():
    df = make_daily_df(n_days=CV_HISTORY_DAYS, revenue_col="revenue")
    config = ForecastingEngineConfig(
        date_col="date",
        interval_method="map",
        conversions_col="conversions",
        revenue_col="revenue",
        periods=5,
    )
    result = ForecastingEngine.fit(df, config)

    assert set(result.targets.keys()) == {"conversions", "revenue"}
    # Independently fit series should not produce identical forecasts.
    conv_yhat = [p.yhat for p in result.targets["conversions"].forecast]
    rev_yhat = [p.yhat for p in result.targets["revenue"].forecast]
    assert conv_yhat != rev_yhat


def test_fit_regressor_missing_future_coverage_raises():
    df = make_daily_df(n_days=60, regressor_col="temp")
    config = ForecastingEngineConfig(
        date_col="date",
        interval_method="map",
        conversions_col="conversions",
        periods=7,
        regressors=["temp"],
    )
    with pytest.raises(ValueError, match="Regressor 'temp' is missing values"):
        ForecastingEngine.fit(df, config)


def test_fit_regressor_with_future_values_succeeds():
    df = make_daily_df(n_days=60, regressor_col="temp")
    config = ForecastingEngineConfig(
        date_col="date",
        interval_method="map",
        conversions_col="conversions",
        periods=7,
        regressors=["temp"],
    )
    future_dates = pd.date_range(
        df["date"].max() + pd.Timedelta(days=1), periods=7, freq="D")
    future_regressors = pd.DataFrame({"ds": future_dates, "temp": 18.0})

    result = ForecastingEngine.fit(df, config, future_regressors=future_regressors)
    assert len(result.targets["conversions"].forecast) == 60 + 7


def test_fit_logistic_growth_applies_cap():
    df = make_daily_df(n_days=60)
    config = ForecastingEngineConfig(
        date_col="date",
        interval_method="map",
        conversions_col="conversions",
        periods=7,
        growth=GrowthMode.LOGISTIC,
        cap=200.0,
        floor=0.0,
    )
    result = ForecastingEngine.fit(df, config)
    assert all(p.yhat <= 200.0 + 1e-6 for p in result.targets["conversions"].forecast)


# --------------------------------------------------------------------- #
#  Yearly terms by the history (docs/dev/design/short-history-forecasts.md)
# --------------------------------------------------------------------- #

GRANULARITIES = [ForecastGranularity.DAILY,
    ForecastGranularity.WEEKLY, ForecastGranularity.MONTHLY]
PERIODS = {ForecastGranularity.DAILY: 14, ForecastGranularity.WEEKLY: 4,
           ForecastGranularity.MONTHLY: 2}


def _config(granularity, **kwargs):
    return ForecastingEngineConfig(date_col="date", conversions_col="conversions",
                                   granularity=granularity, periods=PERIODS[granularity],
                                   interval_method="map", **kwargs)


def make_yearly_df(n_days, amplitude=0.5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    mean = 200 * (1 + amplitude * np.sin(2 * np.pi * t / 365.25))
    return pd.DataFrame({"date": pd.date_range("2022-01-01", periods=n_days),
                         "conversions": rng.poisson(mean).astype(float)})


@pytest.mark.parametrize("granularity", GRANULARITIES)
def test_under_a_year_fits_no_yearly_terms_and_warns(granularity):
    result = ForecastingEngine.fit(make_daily_df(n_days=150), _config(granularity))
    target = result.targets["conversions"]
    assert target.yearly_seasonality is False
    assert target.yearly_seasonality_reason == YearlySeasonalityReason.SHORT_HISTORY
    assert "yearly" not in target.components
    assert any("under a year: no yearly terms were fitted" in w for w in target.warnings)


@pytest.mark.parametrize("granularity", GRANULARITIES)
def test_from_a_year_on_the_holdout_chooses(granularity):
    result = ForecastingEngine.fit(make_yearly_df(400), _config(granularity))
    target = result.targets["conversions"]
    assert target.yearly_seasonality_reason == YearlySeasonalityReason.HOLDOUT
    assert ("yearly" in target.components) == target.yearly_seasonality
    assert not any("under a year" in w for w in target.warnings)


def test_the_holdout_keeps_a_strong_yearly_pattern():
    config = ForecastingEngineConfig(date_col="date", conversions_col="conversions", periods=60,
                                     interval_method="map")
    target = ForecastingEngine.fit(make_yearly_df(
        3 * 365), config).targets["conversions"]
    assert target.yearly_seasonality is True
    assert target.yearly_seasonality_reason == YearlySeasonalityReason.HOLDOUT


@pytest.mark.parametrize("granularity", GRANULARITIES)
@pytest.mark.parametrize("requested", [True, False])
def test_the_caller_chooses(granularity, requested):
    result = ForecastingEngine.fit(make_daily_df(n_days=150),
                                   _config(granularity, yearly_seasonality=requested))
    target = result.targets["conversions"]
    assert target.yearly_seasonality is requested
    assert target.yearly_seasonality_reason == YearlySeasonalityReason.CALLER
    forced = any("Yearly terms were fitted on a history of" in w for w in target.warnings)
    assert forced is requested


def test_the_caller_chooses_from_a_year_on_without_a_warning():
    result = ForecastingEngine.fit(make_yearly_df(400),
                                   _config(ForecastGranularity.DAILY, yearly_seasonality=False))
    target = result.targets["conversions"]
    assert target.yearly_seasonality is False
    assert target.yearly_seasonality_reason == YearlySeasonalityReason.CALLER
    assert target.warnings == []


@pytest.mark.parametrize("periods_per_year,freq,days_per_period",
                         [(364, "D", 1), (52, "7D", 7), (12, "MS", 30)])
def test_a_year_of_rows_covers_a_year(periods_per_year, freq, days_per_period):
    ds = pd.Series(pd.date_range("2023-01-01", periods=periods_per_year, freq=freq))
    assert covered_days(ds, days_per_period) >= YEAR_DAYS
    assert covered_days(ds.iloc[:-1], days_per_period) < YEAR_DAYS


def test_the_rule_without_the_model():
    calls = []

    def mae(on, values):
        calls.append(on)
        return values[on]

    assert choose_yearly(363, None, lambda on: mae(on, {True: 0, False: 1})) == (
        False, "short_history")
    assert calls == []
    assert choose_yearly(364, None, lambda on: mae(
        on, {True: 1, False: 2})) == (True, "holdout")
    assert choose_yearly(364, None, lambda on: mae(
        on, {True: 2, False: 2})) == (False, "holdout")
    assert choose_yearly(364, None, lambda on: mae(
        on, {True: 3, False: 2})) == (False, "holdout")
    assert choose_yearly(30, True, lambda on: mae(on, {})) == (True, "caller")
    assert holdout_length(10, 30) == 5 and holdout_length(400, 30) == 30


def test_the_new_fields_round_trip_through_json():
    result = ForecastingEngine.fit(make_daily_df(
        n_days=60), _config(ForecastGranularity.DAILY))
    assert result.interval_method == IntervalMethod.MAP and result.seed == 0
    back = ForecastingResult.model_validate_json(result.model_dump_json())
    assert back == result
    payload = json.loads(result.model_dump_json())
    assert payload["targets"]["conversions"]["yearly_seasonality_reason"] == "short_history"
    # A result written before these fields still reads.
    for key in ("interval_method", "seed"):
        payload.pop(key)
    for key in ("yearly_seasonality", "yearly_seasonality_reason"):
        payload["targets"]["conversions"].pop(key)
    old = ForecastingResult.model_validate(payload)
    assert old.seed is None and old.targets["conversions"].yearly_seasonality is None


def test_posterior_intervals_follow_the_seed():
    df = make_daily_df(n_days=30)
    config = ForecastingEngineConfig(
        date_col="date", conversions_col="conversions", periods=7)
    assert config.interval_method == IntervalMethod.POSTERIOR
    a = ForecastingEngine.fit(df, config)
    b = ForecastingEngine.fit(df, config)
    c = ForecastingEngine.fit(df, config.model_copy(update={"seed": 1}))
    lower = lambda r: [p.yhat_lower for p in r.targets["conversions"].forecast]  # noqa: E731
    assert lower(a) == lower(b) != lower(c)
    assert a.interval_method == IntervalMethod.POSTERIOR


def test_posterior_intervals_without_seasonal_terms():
    # Weekly data under a year has no seasonal terms; the draws keep their column (C1.14).
    config = _config(ForecastGranularity.WEEKLY).model_copy(
        update={"interval_method": IntervalMethod.POSTERIOR})
    target = ForecastingEngine.fit(make_daily_df(
        n_days=150), config).targets["conversions"]
    assert all(p.yhat_lower <= p.yhat <= p.yhat_upper for p in target.forecast)


def test_fit_holidays_on_weekly_granularity_warns():
    df = make_daily_df(n_days=CV_HISTORY_DAYS)
    config = ForecastingEngineConfig(
        date_col="date",
        interval_method="map",
        conversions_col="conversions",
        granularity=ForecastGranularity.WEEKLY,
        periods=3,
        holidays=[CustomHoliday(holiday="Launch Day", ds="2023-02-01")],
    )
    result = ForecastingEngine.fit(df, config)
    warnings = result.targets["conversions"].warnings
    assert any("exact date" in w for w in warnings)
