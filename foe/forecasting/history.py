"""
The yearly-terms rule and the seeding shared by both forecasting routes
(ForecastingEngine.fit and TrafficForecastingEngine.run_seasonal_forecast).

docs/dev/design/short-history-forecasts.md, sections 5 and 9:

* Under a year of history (the dates cover fewer than 364 days), no yearly terms: the history
  cannot separate a yearly pattern from the trend, and with the terms the forecast can be off by
  multiples of the level.
* From a year on, the model is fitted with and without yearly terms on the history less its last
  horizon, and the setting with the smaller mean absolute error on that horizon is kept; a tie
  keeps the terms out.
* The caller can choose (True or False); True under a year adds a warning.

The model's prediction intervals are drawn from numpy's global random state. ``seeded`` sets it
for the duration of a block and restores it afterwards, so a call is reproducible and leaves the
caller's random state as it found it.

This module does not import the model's package.
"""

from contextlib import contextmanager
from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

# A year of history, in days covered.
YEAR_DAYS = 364

# Optimizer of the maximum a posteriori fits. The model's own choice under 100 rows (Newton)
# takes about 8 s on two years of monthly data with yearly terms; this one reaches the same fit in
# under 0.1 s. Cross-validation reuses a fit's arguments, so its refits use it too.
MAP_OPTIMIZER = "LBFGS"

SHORT_HISTORY = "short_history"
HOLDOUT = "holdout"
CALLER = "caller"


def covered_days(ds: pd.Series, days_per_period: int) -> int:
    """Days the history covers: first to last date, plus the last period."""
    return int((ds.max() - ds.min()).days) + days_per_period


def holdout_length(n_rows: int, horizon: int) -> int:
    """Rows held out for the yearly comparison: the horizon, at most half the history."""
    return max(1, min(horizon, n_rows // 2))


def choose_yearly(
    days: int,
    requested: Optional[bool],
    holdout_mae: Callable[[bool], float],
) -> Tuple[bool, str]:
    """(yearly terms fitted, reason): the caller's choice, else the rule.

    ``holdout_mae(yearly)`` fits the model with or without yearly terms on the shortened history
    and returns its mean absolute error on the held-out rows; it is called only from a year on.
    """
    if requested is not None:
        return bool(requested), CALLER
    if days < YEAR_DAYS:
        return False, SHORT_HISTORY
    mae_on, mae_off = holdout_mae(True), holdout_mae(False)
    return bool(mae_on < mae_off), HOLDOUT


def yearly_warnings(days: int, yearly: bool) -> List[str]:
    """Warnings for a history under a year, with or without yearly terms."""
    if days >= YEAR_DAYS:
        return []
    if yearly:
        return [
            f"Yearly terms were fitted on a history of {days} days, under a year: the history "
            "cannot separate a yearly pattern from the trend, and the forecast can be far off."
        ]
    return [
        f"The history covers {days} days, under a year: no yearly terms were fitted, and a "
        "yearly pattern in the data would be read as trend."
    ]


def keep_draw_columns(params: dict) -> None:
    """Give the coefficient draws of a sampled fit their column again.

    With a single seasonal or regressor column (weekly or monthly data without yearly terms) or a
    single changepoint, the draws come back as a vector, and prediction fails on the shapes.
    """
    for name in ("beta", "delta"):
        draws = params.get(name)
        if draws is not None and np.ndim(draws) == 1:
            params[name] = np.reshape(draws, (-1, 1))


@contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Seed numpy's global random state inside the block; restore it afterwards."""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)
