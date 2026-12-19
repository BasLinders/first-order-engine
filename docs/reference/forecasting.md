# Forecasting

## Yearly terms and intervals on short histories

Both forecasting routes, `ForecastingEngine.fit` and the pre-test
`TrafficForecastingEngine.run_seasonal_forecast`, choose the model's yearly terms from the
history and compute the intervals from posterior draws of the parameters
(design note `docs/dev/design/short-history-forecasts.md`).

**Yearly terms.**

- Under a year of history (the dates cover fewer than 364 days, at any granularity), no yearly
  terms. Such a history cannot tell a yearly pattern from the trend, and with the terms the
  forecast can be off by multiples of the level. The result warns that a yearly pattern in the
  data would be read as trend.
- From a year on, the model is fitted with and without yearly terms on the history less its last
  `periods` points (at most half the history). The setting with the smaller mean absolute error
  on those points is kept, then fitted on the whole history. A tie keeps the terms out.
- `yearly_seasonality=True` or `False` overrides the rule. True under a year adds a warning.

Each target says what was fitted: `yearly_seasonality` (true or false) and
`yearly_seasonality_reason`, which is `short_history`, `holdout` or `caller`. The pre-test
dictionary has the same keys, one value per series (`count`, `value`).

**Intervals.**

- `interval_method="posterior"` (the default) samples the parameters, with 300 draws. The
  intervals then include the uncertainty of the level, slope and seasonal coefficients, which
  dominates on short histories. A sampled fit takes about 0.5 s on 30 days of daily data and
  3–5 s on a year to eighteen months.
- `interval_method="map"` fits the parameters at their maximum a posteriori estimate. That is
  faster, and its intervals fall short on short histories: 0.40 coverage at 14 days and 0.80 at
  30 days, against 0.99–1.00 with sampling.
- The holdout fits and the cross-validation always use the maximum a posteriori fit.
- `seed` (default 0) seeds the draws and the interval simulation. The same call gives the same
  forecast, and the result echoes the seed and the interval method. Your own random state is
  left as it was.

**Measured.** Daily series at 200 a day, with a trend of 0.03% a day, a weekly pattern of ±15%,
a yearly pattern of 0 or ±20% with a random phase, day noise and Poisson counts. The forecast
covers 30 days, with 40 replicates a cell. Error is the median, over the replicates, of the mean
absolute difference from the true mean, relative to that mean. Coverage is the share of observed
days inside the 95% intervals. The comparison column gives the better of yearly terms always on
and always off, both at the maximum a posteriori fit. Calibration cells:
`tests/calibration/test_forecast_history*.py`.

| History (days) | Yearly pattern | Error, default call | Error, better fixed setting | Coverage, default call |
|---|---|---|---|---|
| 30 | none | 5.7% | 4.2% | 0.99 |
| 30 | ±20% | 6.6% | 5.5% | 0.99 |
| 120 | none | 2.9% | 2.0% | 0.95 |
| 120 | ±20% | 4.3% | 4.9% | 0.94 |
| 240 | none | 1.7% | 1.3% | 0.93 |
| 240 | ±20% | 4.9% | 7.0% | 0.89 |
| 364 | none | 1.6% | 1.2% | 0.93 |
| 364 | ±20% | 7.2% | 6.4% | 0.85 |
| 548 | none | 1.3% | 1.1% | 0.93 |
| 548 | ±20% | 2.1% | 2.0% | 0.94 |

Reading the table:

- Before this rule, yearly terms were always on. With them, the error at 30 days was 280–376%
  (note §4).
- Under four months, the default call is 0.9–1.5 points behind the better fixed setting. The
  posterior point forecast on so few days moves away from the maximum a posteriori one, and the
  intervals are the gain.
- With a yearly pattern, histories of 240 and 364 days miss more often (coverage 0.89 and 0.85).
  Under a year the pattern cannot be seen. At exactly a year, the holdout keeps the yearly terms
  in only about 15% of replicates. Either way the model reads the pattern as trend, and sampling
  cannot fix a wrong model. With the terms always on, coverage at 364 days was 0.81.

::: foe.forecasting
