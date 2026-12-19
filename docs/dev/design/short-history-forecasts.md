# Forecasts from less than two years of daily history (roadmap item C1.14)

Status: **implemented 2026-12-19**; decisions in §9. Settled during implementation:

- **One rule for both routes,** in `foe/forecasting/history.py` (it does not import the model's
  package):
  - the history covers the days from its first to its last date, plus one period;
  - the holdout is the last `periods` points, at most half the history;
  - a holdout fit that fails loses the comparison.
- **Defaults.** `interval_method` is `posterior` or `map`. `seed` defaults to 0 and lies in
  [0, 2³¹).
- **Optimizer of the maximum a posteriori fits.** Under 100 rows the model picks Newton's method
  itself. On two years of monthly data with yearly terms, that took about 8 s for one fit and 22 s
  for a cross-validation. LBFGS reaches the same fit in under 0.1 s, so every maximum a posteriori
  fit uses it, and the cross-validation refits reuse a fit's arguments. Under 100 rows the point
  forecast moves within the fitter's tolerance: 0.8% in one weekly example.
- **Cross-validation with posterior intervals** runs on a separate maximum a posteriori fit of the
  chosen setting. Cross-validation refits the model at each cutoff, and with sampling that would
  multiply the cost.
- **Draw shapes.** Weekly or monthly data without yearly terms has a single regression column.
  The sampled draws for it come back as a vector, and prediction fails, so they get their column
  back after the fit.
- **Seeding** sets numpy's global random state around the fit and the prediction and restores it
  afterwards. The sampler gets the seed as well.
- **Calibration slice** (§7):
  - four modules on four runners: `test_forecast_history.py` (30, 120 and 240 days),
    `test_forecast_history_364.py`, and at 548 days `test_forecast_history_548.py` (no yearly
    pattern) and `test_forecast_history_548_yearly.py` (±20%). 40 replicates a cell. On a CI
    runner the first two take about 4 minutes; both 548-day cells together took 10.5 minutes,
    hence their split;
  - cross-validation is skipped in the cells, since it is not part of the claims;
  - the coverage claim allows at most 0.05 of days outside the 95% intervals, with 4 Monte Carlo
    standard errors from the spread of the replicates' shares.
- **Coverage reference rows.** Cells with a yearly pattern under a year are reference rows for
  coverage (§4.4), and so is the cell at 364 days. On a year of history the holdout keeps the
  yearly terms in about 15% of replicates, and coverage is 0.85. With the terms always on it is
  0.81.
- **Measured error.** All 20 cells pass. The default call's median error is within 2 points of
  the better fixed setting everywhere. Under four months it is 0.9–1.5 points behind: the
  posterior point forecast on so few days moves away from the maximum a posteriori one. Coverage
  is 0.93–0.99 without a yearly pattern. The table is in `docs/reference/forecasting.md`.
- **Tests outside the slice** fit at the maximum a posteriori estimate where the intervals are not
  under test, to keep the default suite short.

Both forecasting routes fit yearly seasonality whatever the length of the history:
`ForecastingEngine.fit` at every granularity, and the pre-test seasonal forecast
(`TrafficForecastingEngine.run_seasonal_forecast`), which accepts 14 days. Below a year the yearly
terms are not identified, and the forecast extrapolates whatever they absorbed. The prototype (§4)
confirms the pilot behind the item and finds a second cause for the short intervals: below about
two months of history the intervals leave out the uncertainty of the fitted parameters.

## 1. Goal

- A forecast from a short history is no worse than one without yearly terms, and a forecast from
  a long one keeps a yearly pattern that is in the data.
- The 95% intervals cover close to 95% of the held-out days, or the result says what they cover.
- The result says which seasonal terms were fitted and why.

## 2. Today

- `ForecastingEngine._seasonality_flags`: yearly on at every granularity, weekly on for daily
  data. The only check on length is a warning for monthly data with fewer than 24 periods.
- `run_seasonal_forecast`: yearly and weekly on, from 14 rows.
- The model's default interval width is 80%; both routes pass their own (`interval_width`,
  default 0.95; `interval`, default 0.95).
- The model is fitted at its maximum a posteriori estimate; the intervals come from simulated
  future trends and the observation noise (§3).

## 3. Sources

- **Taylor & Letham (2018)**, *Forecasting at scale*, The American Statistician 72(1); read in
  the open preprint (PeerJ Preprints 5:e3190v2, CC BY 4.0, from the authors' employer's
  publication page). Tier 1. The preprint does not state that it matches the published version.
  - §3.2, eq. (5)–(6): seasonality is a Fourier series of order N, N = 10 for yearly and N = 3
    for weekly, with a Normal(0, σ²) smoothing prior on the coefficients; 2N parameters a period.
  - §3.4: "we use [L-BFGS] to find a maximum a posteriori estimate, but also can do full
    posterior inference to include model parameter uncertainty in the forecast uncertainty."
  - §3.1.4: the intervals come from simulated future trends, and "we do not expect the
    uncertainty intervals to have exact coverage."
  - Fig. 4 discussion: with one year of data the model "has slightly overfit the yearly
    seasonality."
  - The paper gives no minimum history for a seasonal component.
- **Hyndman & Athanasopoulos**, *Forecasting: Principles and Practice*, 3rd ed. (open online).
  - §12.1: "if we have only 180 days of data, we may ignore the annual seasonality"; seasonal
    terms should be "just the ones that are likely to be present in the data."
  - §12.2, on this model: it "works best with time series that have strong seasonality and
    several seasons of historical data."
  - §9.8: "As with most prediction interval calculations, [the] intervals tend to be too narrow.
    This occurs because only the variation in the errors has been accounted for. There is also
    variation in the parameter estimates, and in the model order, that has not been included."
  - §13.7: with short series "there is not enough data to allow some observations to be withheld
    for testing purposes."
  - No section states a minimum number of seasons for any method.

Neither source gives a history length at which yearly terms become safe. The rule in §5 rests on
the prototype and on identification: a yearly pattern cannot be told from trend with less than one
cycle of it.

## 4. What the prototype found

Daily series: a level of 200 or 5,000 a day, a slight trend (0.03% a day), a weekly pattern
(±15%), a yearly pattern of amplitude 0 or ±20% with a random phase, day-level noise (lognormal,
sd 0.05) and Poisson counts. A 30-day forecast; the error is the mean absolute difference from the
true mean over the 30 days, relative to that mean; coverage is the share of the 30 observed days
inside the 95% interval. 40 replicates a cell; median error with the 90th percentile in brackets.
The tables show multiplicative seasonality (the engine's default) at 200 a day; additive
seasonality and 5,000 a day give the same picture (the error at 5,000 a day is lower where noise
dominates, coverage within a few points). About 3 minutes on 12 processes.

### 4.1 No yearly pattern in the data

| History (days) | Yearly on (today) | Yearly off | Rule of §5 |
|---|---|---|---|
| 14 | 6,158% (27,669%), coverage 0.01 | 10.4% (27.6%), 0.45 | as off |
| 30 | 280% (5,532%), 0.07 | 5.2% (10.2%), 0.77 | as off |
| 60 | 355% (1,270%), 0.10 | 3.4% (5.3%), 0.90 | as off |
| 120 | 6.5% (27.0%), 0.68 | 2.0% (2.8%), 0.91 | as off |
| 240 | 11.8% (29.6%), 0.57 | 1.5% (2.3%), 0.93 | as off |
| 364 | 3.3% (9.8%), 0.86 | 1.2% (1.9%), 0.92 | 1.3% (2.0%), 0.92 |
| 548 | 1.8% (2.9%), 0.92 | 1.0% (1.5%), 0.94 | 1.0% (2.1%), 0.93 |
| 730 | 1.5% (2.4%), 0.92 | 0.9% (1.2%), 0.93 | 1.0% (1.8%), 0.93 |

### 4.2 A yearly pattern of ±20%

| History (days) | Yearly on (today) | Yearly off | Rule of §5 |
|---|---|---|---|
| 14 | 6,464% (28,701%), 0.02 | 11.4% (24.2%), 0.46 | as off |
| 30 | 376% (3,188%), 0.07 | 5.3% (10.7%), 0.76 | as off |
| 60 | 343% (1,223%), 0.12 | 4.3% (8.3%), 0.85 | as off |
| 120 | 10.3% (21.3%), 0.64 | 6.1% (10.1%), 0.85 | as off |
| 240 | 12.9% (31.4%), 0.53 | 5.7% (10.5%), 0.84 | as off |
| 364 | 5.8% (10.8%), 0.81 | 8.4% (12.6%), 0.80 | 5.6% (10.5%), 0.85 |
| 548 | 2.2% (3.0%), 0.92 | 10.4% (16.7%), 0.69 | 2.4% (5.1%), 0.89 |
| 730 | 1.9% (2.9%), 0.92 | 15.2% (21.7%), 0.59 | 1.9% (2.9%), 0.92 |

### 4.3 Reading the tables

- **Below a year, yearly terms only do harm**, with a yearly pattern in the data or without one.
  At 14 to 60 days the forecast is off by multiples of the level. A yearly pattern that the
  history cannot show is read as trend: without the terms the error is 4.0–6.1% at 120–240 days,
  with them 7.7–13.0% (§4.2 and the other levels and modes).
- **From a year on, which setting is better depends on the data.** Without a yearly pattern the
  terms cost 0.2–2.8 points; with one, leaving them out costs 2.3–13.3 points and grows with the
  history (both levels, both modes).
- **A fixed threshold at two years** (yearly on from 730 days) gives 10.4% at 548 days with a
  yearly pattern, against 2.2% with the terms.
- **A fixed threshold at one year** (on from 364 days) is today's behaviour from a year on:
  1.0–4.0% without a yearly pattern, where the rule of §5 gives 0.7–1.3%.
- **The rule of §5** (off below a year; from a year on, the setting with the smaller error on the
  last 30 days of the history) is within 0.1 point of the better fixed setting in 18 of the 24
  cells at a year or more (both levels, both modes), within 0.22 in four more, and 0.9 and 1.7
  points behind it in two (364 days, 5,000 a day, with a yearly pattern: 3.6% against 2.7%
  additive, 5.9% against 4.2% multiplicative). Its 90th percentile is wider with a yearly
  pattern (5.1% against 3.0% at 548 days), from replicates where the holdout picked the wrong
  setting.
- **The cost of the yearly terms in time is small:** a fit with cross-validation takes 0.4–0.7 s
  on 365 or 730 days, with or without yearly terms, in either mode. The 8 s a refit recorded on
  2026-12-15 did not reproduce.

### 4.4 Intervals

With the right seasonal terms the intervals still fall short below two months of history. Yearly
off, no yearly pattern, multiplicative, 200 a day, 40 replicates:

| History (days) | Coverage, maximum a posteriori | Coverage, posterior sampling (300 draws) |
|---|---|---|
| 14 | 0.40 | 1.00 |
| 30 | 0.80 | 0.99 |
| 60 | 0.87 | 0.96 |
| 240 | 0.93 | 0.95 |

A sampled fit took about 1 s at 14–30 days and 1.5–2 s at 60–240 days on a lightly loaded
machine, against 0.1–0.3 s.

At a year or more (20 replicates, yearly terms as in the data): maximum a posteriori 0.93–0.94,
except 0.81 at 364 days with a yearly pattern; posterior sampling 0.93–0.95. Sampling moved the median
error by at most 0.3 point. One sampled fit takes 2.4–7.2 s at 364–730 days on one process, against
0.1–0.2 s.

The cause is the one §3.4 of the paper and §9.8 of the textbook name: the maximum a posteriori
fit leaves out the uncertainty of the level, slope and seasonal coefficients, which dominates
when the history is short. Where the yearly pattern is read as trend (§4.2, below a year), the
intervals also miss because the model is wrong (0.78–0.85 at 120–240 days, both levels and
modes); sampling cannot fix that.

## 5. Fix

1. **Yearly terms by the history.** With less than a year of history (the dates span fewer than
   364 days), no yearly terms. From a year on, fit the model with and without them on the history
   less its last `periods` points (the forecast horizon), and keep the setting with the smaller
   mean absolute error on those points; a tie keeps them out. Then fit the chosen setting on the
   whole history. The same at every granularity, by the span in days; at weekly or monthly
   granularity the comparison uses the horizon in that granularity.
2. **The caller can choose:** `yearly_seasonality` (None: the rule above; True or False: as
   given). True on less than a year adds a warning.
3. **The result says what was fitted:** `yearly_seasonality` (bool) and
   `yearly_seasonality_reason` (`short_history`, `holdout`, `caller`) on each
   `SingleTargetForecast` and in the pre-test dict.
4. **Intervals** (decision 4): posterior sampling for the final fit, seeded; the holdout fits and
   cross-validation stay at the maximum a posteriori estimate.
5. **A warning below a year** says that the history covers N days, that no yearly terms were
   fitted, and that a yearly pattern would be read as trend.

## 6. Output changes

- `ForecastingEngineConfig.yearly_seasonality: Optional[bool] = None`; `run_seasonal_forecast`
  takes `yearly_seasonality=None`.
- `SingleTargetForecast.yearly_seasonality`, `yearly_seasonality_reason`; the same keys in the
  pre-test dict.
- `ForecastingEngineConfig.interval_method` (`posterior` default, `map`; decision 4) and a seed on
  both routes, echoed in the result (C1.18 folded in, decision 5).
- The monthly 24-period warning is replaced by the rule's warning (decision 3).
- New optional fields only: `schema_version` unchanged; a `changed` fragment (the same call gives
  another forecast).
- `docs/reference/forecasting.md`: the rule, the measured error and coverage of §4.

## 7. Tests and calibration

- Unit tests: the rule's three paths and the caller override at daily, weekly and monthly
  granularity; the warning; the new fields round-trip through JSON; the pre-test keys.
- Calibration slice `tests/calibration/test_forecast_history.py` (added to the CI matrix): the
  §4 generator at 30, 120, 240, 364 and 548 days, with and without a yearly pattern, 200 a day,
  multiplicative, 40 replicates. Each cell checks the median error against the better fixed
  setting (within 2 points) and the 95% coverage against a floor set from §4 with the Monte Carlo
  error (40 replicates × 30 days). Target about 2 minutes on 4 processes; timed before the full
  run.
- No R oracle: the R implementation of this model is the same model, not an independent check.
  The reference is the simulated truth.

## 8. What this does not fix

- Holidays, regressors and logistic growth are not part of the grid; the rule applies to them
  unchanged.
- The rule needs one fit per setting on the shortened history: two more fits a target from a
  year of history on.
- A yearly pattern that the history does not show is read as trend below a year; no rule can
  find it, and the warning says so.

## 9. Decisions

Each decision states what was chosen and why; the alternative follows.

1. **Yearly terms off below a year, chosen on a holdout from a year on** (§5, fix 1): the lowest
   error in §4 short of knowing the data. Alternatives:
   - on from a year: today's behaviour from a year on, 1.0–4.0% without a yearly pattern where
     the rule gives 0.7–1.3%;
   - on from two years: 10.4% at 548 days with a yearly pattern;
   - off unless the caller asks: the error grows to 15% at 730 days when the caller does not.
2. **A caller override** `yearly_seasonality` (None, True, False); True below a year is allowed
   with a warning. Alternative: refuse True below a year.
3. **The same rule at every granularity**, by span in days, replacing the monthly 24-period
   warning. Alternative: daily only, keeping the monthly warning; the grid is daily, and the
   weekly and monthly paths rest on the same identification argument.
4. **Posterior sampling for the final fit by default** (300 draws), with `interval_method="map"`
   to opt out: coverage 0.93–1.00 against 0.40–0.94, at 1–7 s a target. Alternatives:
   - keep the maximum a posteriori intervals and state the measured coverage in the warning and
     the docs: no cost, but 40% coverage at 14 days on the pre-test route;
   - sampling only as an option, maximum a posteriori by default.
5. **Seed the forecasts here (C1.18 folded in):** sampling adds random draws, so both routes take
   a `seed` (default fixed) and echo it, and C1.18's strict expected failure is removed.
   Alternative: keep C1.18 separate and seed only the new sampling.
6. **Released as a change in behaviour** (`changed` fragment): the same call gives other forecasts
   and intervals. Alternative: a `fixed` fragment.
