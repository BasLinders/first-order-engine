"""
foe.forecasting: Prophet-based forecasting of conversions and
revenue, plus mock data for demos and tests.

Import from this package (``from foe.forecasting import ForecastingEngine``); the
submodules are an implementation detail.

ForecastingEngine is loaded on first access, so importing the mock data
generator does not import Prophet.
"""

from foe.forecasting.mock_data import MockForecastDataset, generate_mock_forecast_data

__all__ = [
    "ForecastingEngine",
    "generate_mock_forecast_data",
    "MockForecastDataset",
]


def __getattr__(name):
    if name == "ForecastingEngine":
        from foe.forecasting.engine import ForecastingEngine

        return ForecastingEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
