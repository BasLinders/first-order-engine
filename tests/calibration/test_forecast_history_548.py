"""
Calibration cells of the forecasting engine on daily histories of 548 days without a yearly
pattern (roadmap C1.14). Shared code, claims and series: `_forecast_history.py`; the other
cells are in `test_forecast_history.py`, `test_forecast_history_364.py` and
`test_forecast_history_548_yearly.py`.
"""

import itertools

import pytest

from _forecast_history import check_coverage, check_error, precompute

pytestmark = pytest.mark.calibration

REPS = 40
GRID = list(itertools.product((548,), (0.0,)))


@pytest.fixture(scope="module", autouse=True)
def _precomputed(request):
    precompute(request, GRID, REPS)
    yield


@pytest.mark.parametrize("days,amplitude", GRID)
def test_error_against_the_better_fixed_setting(calibration_report, days, amplitude):
    check_error(calibration_report, days, amplitude, REPS)


@pytest.mark.parametrize("days,amplitude", GRID)
def test_interval_coverage(calibration_report, days, amplitude):
    check_coverage(calibration_report, days, amplitude, REPS)
