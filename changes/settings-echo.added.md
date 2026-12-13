# settings echo and input hash

- **`analysis_settings`** on every experiment result: a field of `FrequentistResult`,
  `BoschlooResult`, `BayesianResult`, `ContinuousMetricResult` and `DecisionRiskResult`, and a key
  of the dicts of `run_lin_adjustment`, both SRM checks and both interaction methods. It holds
  `foe.core.models.AnalysisSettings`: the settings as used (alpha before and after correction,
  the correction, the alternative, φ, the priors, `n_samples`, `seed`, the continuous engine's
  thresholds, the SRM weights), `input_hash`, `look_id` and `foe_version`. `null` marks a setting
  the method does not use.
- **`input_hash`**: the SHA-256 of the data analysed. Variant labels and column names are
  excluded, so renaming them leaves the hash unchanged. The format is in `docs/stability.md`.
- **`look_id`** on `ExperimentInput`, and as an argument of `run_lin_adjustment` and
  `run_comparison_suite`: your identifier for this look at the data, echoed in
  `analysis_settings`.
- **New flag `fixed_horizon_peeking`** (diagnostic) on fixed-horizon results given a `look_id`:
  `FrequentistResult`, `BoschlooResult`, Lin rows and `ContinuousMetricResult`.
- **`seed`** argument of `BayesianEngine.run_probability_analysis`. The seed used is echoed, and
  passing it back reproduces the result exactly.
- New public models `AnalysisSettings`, `BetaPriorSettings`, `LiftPriorSettings` and the
  `Correction` enum in `foe.core.models`, with JSON schemas.
