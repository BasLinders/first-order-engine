# defined results for degenerate inputs in planners, Welch's test, forecasting and charts

Inputs at the edges gave NaN, a crash or a wrong number where a defined result belongs:

- **`calculate_fixed_sample_size`**: a target rate `baseline_cr * (1 + mde_relative)` above 1
  failed with "cannot convert float NaN to integer", or returned 1 visitor; a power of 0 or 1
  raised an `OverflowError`. Both now return the planners' invalid-input result
  (`n_per_variant` 0, with a conclusion that names the problem), as does alpha outside (0, 1).
  The same check on alpha and power applies to `calculate_fixed_sample_size_continuous` and
  `calculate_fixed_sample_size_rpv`.
- **`calculate_power_binomial`**: a baseline rate of 1 gave a power of NaN ("a nan% chance");
  it is now an invalid input with power 0.
- **`BehavioralEngine.run_welch_inference`**: two groups constant at the same value gave a
  p-value of NaN, which is not JSON-safe; it is now 1. A variant with fewer than two values
  returns `{"error": ...}` instead of a NaN p-value.
- **`ForecastingEngine.fit`**: a history with a day of 0 failed with a `KeyError` whenever the
  cross-validation ran (the percentage error divides by the actual values). The forecast is now
  returned without cross-validation metrics, as for other histories where they cannot be computed.
- **`VizEngine`**: `get_frequentist_forest_plot` failed on a result whose `uplift` is None (a
  control without conversions); that row now has None for the point and the error bars.
  `get_z_distribution_coords` returned NaN coordinates for a standard error that is NaN, infinite
  or negative, and `get_power_curve_coords` NaN powers at a control rate of 0; both now return
  empty coordinates with a caption that says why.
