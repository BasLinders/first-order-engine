# forecasts choose their yearly terms from the history, and intervals are sampled and seeded

Both forecasting routes, `ForecastingEngine.fit` and
`TrafficForecastingEngine.run_seasonal_forecast`, give other forecasts for the same call.

- **Yearly terms by the history.** Under a year of history (fewer than 364 days covered, at any
  granularity) no yearly terms are fitted, and a warning says that a yearly pattern would be read
  as trend. From a year on, the model is fitted with and without them on the history less its
  last `periods` points, and the better setting on those points is kept. With yearly terms always
  on, a 30-day daily history gave forecasts off by 280–376% of the level. With the rule the error
  is 5.7–6.6%.
- **You can choose:** `yearly_seasonality` (None: the rule; True or False: as given) on
  `ForecastingEngineConfig` and `run_seasonal_forecast`. True under a year adds a warning.
- **The result says what was fitted:** `yearly_seasonality` and `yearly_seasonality_reason`
  (`short_history`, `holdout`, `caller`) on each `SingleTargetForecast`, and the same keys in
  the pre-test dictionary, per series.
- **Intervals from posterior draws** (300) by default. The maximum a posteriori intervals covered
  40% of days at 14 days of history and 80% at 30. The sampled ones cover 93–99% on histories
  without a yearly pattern. `interval_method="map"` keeps the faster intervals. A sampled fit takes
  about 0.5 s on 30 days and 3–5 s on a year or more.
- **Seeded:** `seed` (default 0) on both routes, echoed with `interval_method` in the result.
  The same call gives the same intervals, and the caller's numpy random state is left unchanged.
- The monthly warning about fewer than 24 periods is replaced by the warning under a year.
- New optional fields only; `schema_version` is unchanged.

Details: `docs/reference/forecasting.md`.
