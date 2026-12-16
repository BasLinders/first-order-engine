# `analyze()`: the SRM check and one method in one result

`from foe import analyze` (also `foe.analysis.analyze`) analyses one conversion metric of an
A/B/n experiment in one call. It runs the sample ratio mismatch check on the visitor counts, then
the method you choose, and returns one `AnalysisResult`:

- `method`: `fixed` (the score test of `run_synthesis`), `exact` (Boschloo), `bayesian`,
  `sequential` (the mixture sequential test) or `group_sequential`. Every number comes from the
  engine you would otherwise call; a comparison equals a direct engine call on the same input.
- `arms` (label, visitors, conversions, rate), `srm` (the `SrmCheck`), `comparisons` (one result
  per challenger, in arm order: `FrequentistResult`, `BoschlooResult`, `BayesianResult`,
  `SequentialTrajectory` or `GroupSequentialTrajectory`).
- `risk_flags`: every part's flags without duplicates. `srm_detected` is a gating flag: the
  comparisons are still computed, but explain the mismatch before reading them.
- `analysis_settings`: the method's settings echo, plus `srm_alpha` (0.01) and
  `expected_ratio` (`expected_split`, equal weights when not given).
- `to_arrays()`: one NumPy array per numeric comparison field, one entry per challenger (the
  final look for the sequential methods). JSON with `to_json` / `from_json("AnalysisResult", ...)`.
- `guardrails` and `secondary` are always empty and `recommendation` is always `None`; later
  releases fill them.

Each method takes its own options model: `FixedOptions` (`alternative`, `reduction_factor`),
`ExactOptions` (`alternative`, `max_visitors_per_arm`, `sampling_points`), `BayesianOptions`
(`beta_prior`, `lift_prior`, `history`, `n_samples`, `seed`), `SequentialOptions` (`tau`
required, `type_ii_error`, `max_visitors`) and `GroupSequentialOptions` (`max_visitors`
required, `spending_function`, `alternative`). Options of another method raise. `alpha`
(default 0.05) applies to every method except `bayesian`, which has no significance level and
raises if one is given. The sequential methods take `looks`, the cumulative counts per variant and
date as `SequentialDataPoint`s, and compare each challenger with the first variant; each
variant's latest look must equal its counts.

New optional field on every result's `analysis_settings`: `srm_alpha` (`null` outside
`analyze()`). The engines are unchanged.
