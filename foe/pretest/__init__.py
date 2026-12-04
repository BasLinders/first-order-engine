"""
foe.pretest: pre-test planning -- sample size, MDE, power, and the traffic
forecast that feeds seasonal MDEs.

Import from this package (``from foe.pretest import PretestEngine``); the
submodules are an implementation detail.

TrafficForecastingEngine is loaded on first access, so importing
PretestEngine does not import Prophet.
"""

from foe.pretest.engine import PretestEngine

__all__ = [
    "PretestEngine",
    "TrafficForecastingEngine",
]


def __getattr__(name):
    if name == "TrafficForecastingEngine":
        from foe.pretest.forecasting import TrafficForecastingEngine

        return TrafficForecastingEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
