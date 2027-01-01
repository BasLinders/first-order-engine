"""
Shared code of the forecasting engine's calibration cells on short daily histories (roadmap
C1.14, docs/dev/design/short-history-forecasts.md, sections 4 and 7). The cells are split over
four modules so that CI runs them on four runners, about 4 to 5 minutes each on a 4-core
runner: `test_forecast_history.py` (histories under a year: 30, 120 and 240 days),
`test_forecast_history_364.py`, and at 548 days `test_forecast_history_548.py` (no yearly
pattern) and `test_forecast_history_548_yearly.py` (+-20%), where a posterior fit takes 3 to 5 s.
40 replicates a cell. Cell ids and seeds do not depend on the module.

Daily series: a level of 200 a day, a trend of 0.03% a day, a weekly pattern of +-15%, a yearly
pattern of amplitude 0 or +-20% with a random phase, day-level noise (lognormal, sd 0.05) and
Poisson counts; a 30-day forecast. The error of a forecast is the mean absolute difference from
the true mean over the 30 days, relative to that mean; coverage is the share of the 30 observed
days inside the 95% interval. The reference is the simulated truth: the R implementation of this
model is the same model, not an independent check. Cross-validation is not part of the claims
and is skipped (a horizon longer than the history).

Claims, per history and yearly amplitude:

- error: the engine's default call (the yearly rule, posterior intervals) has a median error at
  most 2 points above the better of the two fixed settings (yearly terms on, off; maximum a
  posteriori fits) in the same cell;
- coverage: the share of observed days outside the engine's 95% intervals is at most 0.05, with
  4 Monte Carlo standard errors from the spread of the replicates' shares.

Cells with a yearly pattern under a year are reference rows for coverage: the history cannot show
the pattern, the model reads it as trend, and the intervals miss for that reason (note §4.4; the
result carries a warning). So is the cell with a yearly pattern at 364 days: on a year of history
the holdout keeps the yearly terms in about 15% of replicates, and coverage is about 0.85 (0.81
with the terms always on, the behaviour before C1.14). The point forecast of these cells is still
gated.
"""

import logging
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from _cells import AT_MOST, REFERENCE, cell_id, evaluate, seed_for
from foe.core.models import ForecastingEngineConfig, IntervalMethod
from foe.forecasting import ForecastingEngine
from foe.forecasting.history import YEAR_DAYS

ENGINE = "forecast_history"
HORIZON = 30
LEVEL = 200.0
ERROR_MARGIN = 0.02
MISS = 0.05
NO_CV = 10_000  # a cross-validation horizon longer than any history here: no cross-validation
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))

_RESULTS = {}


def _series(seed, days, amplitude):
    """History, true mean over the horizon, observed horizon."""
    rng = np.random.default_rng(seed)
    t = np.arange(days + HORIZON)
    phase = rng.uniform(0, 365.25)
    mean = (LEVEL * (1 + 0.0003 * t) * (1 + 0.15 * np.sin(2 * np.pi * t / 7))
            * (1 + amplitude * np.sin(2 * np.pi * (t + phase) / 365.25)))
    # exp(-sd^2 / 2) keeps the lognormal day noise at mean 1.
    y = rng.poisson(mean * np.exp(rng.normal(0, 0.05, t.size) - 0.00125)).astype(float)
    history = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=days),
                            "conversions": y[:days]})
    return history, mean[days:], y[days:]


def _forecast(history, **settings):
    config = ForecastingEngineConfig(date_col="date", conversions_col="conversions",
                                     periods=HORIZON, cv_horizon_periods=NO_CV, **settings)
    return ForecastingEngine.fit(history, config).targets["conversions"].forecast[-HORIZON:]


def replicate(days, amplitude, seed):
    """Errors of the default call and of the two fixed settings; the default call's coverage."""
    for name in ("cmdstanpy", "prophet"):
        logging.getLogger(name).disabled = True
    history, mean, observed = _series(seed, days, amplitude)

    def error(points):
        return float(np.mean(np.abs(np.array([p.yhat for p in points]) - mean)) / mean.mean())

    default = _forecast(history)
    lower = np.array([p.yhat_lower for p in default])
    upper = np.array([p.yhat_upper for p in default])
    fixed = [error(_forecast(history, interval_method=IntervalMethod.MAP,
                             yearly_seasonality=on)) for on in (True, False)]
    covered = float(np.mean((observed >= lower) & (observed <= upper)))
    return error(default), fixed[0], fixed[1], covered


def _cell_seed(days, amplitude):
    return seed_for(cell_id(ENGINE, "replicates", days=days, amplitude=amplitude))


def _jobs(grid, reps):
    return [(days, amplitude, _cell_seed(days, amplitude) + r)
            for days, amplitude in grid for r in range(reps)]


def precompute(request, grid, reps):
    """When both tests of a cell run (most of a module), compute every replicate in WORKERS
    processes first; a lone test computes its cell as it comes."""
    selected = sum(1 for item in request.session.items if item.module is request.module)
    jobs = [j for j in _jobs(grid, reps) if j not in _RESULTS]
    if WORKERS > 1 and selected >= 2 and jobs:
        with ProcessPoolExecutor(WORKERS) as pool:
            for job, result in zip(jobs, pool.map(replicate, *zip(*jobs))):
                _RESULTS[job] = result


def _cell(days, amplitude, reps):
    rows = []
    for job in _jobs([(days, amplitude)], reps):
        if job not in _RESULTS:
            _RESULTS[job] = replicate(*job)
        rows.append(_RESULTS[job])
    return np.array(rows)


def check_error(report, days, amplitude, reps):
    rows = _cell(days, amplitude, reps)
    default, on, off = (float(np.median(rows[:, j])) for j in range(3))
    cid = cell_id(ENGINE, "median_error", days=days, amplitude=amplitude)
    row = evaluate(ENGINE, "median_error", AT_MOST, min(on, off), default, reps,
                   _cell_seed(days, amplitude), cid, slack=ERROR_MARGIN, se=0.0)
    report.append(row)
    assert row.passed is not False, row.message(
    ) + f"; yearly on {on:.4f}, off {off:.4f}"


def check_coverage(report, days, amplitude, reps):
    rows = _cell(days, amplitude, reps)
    missed = 1.0 - rows[:, 3]
    se = float(missed.std(ddof=1) / np.sqrt(reps)
               ) or float(np.sqrt(MISS * (1 - MISS) / reps))
    kind = REFERENCE if (amplitude > 0 and days <= YEAR_DAYS) else AT_MOST
    cid = cell_id(ENGINE, "interval_miss", days=days, amplitude=amplitude)
    row = evaluate(ENGINE, "interval_miss", kind, MISS, float(missed.mean()), reps,
                   _cell_seed(days, amplitude), cid, se=se)
    report.append(row)
    assert row.passed is not False, row.message()
