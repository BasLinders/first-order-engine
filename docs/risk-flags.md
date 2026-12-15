# Risk flags

Every experiment result carries `risk_flags`: a list of codes for conditions that change how the
result should be read, as a `risk_flags` field of `foe.core.models.RiskFlag` values. A `RiskFlag`
compares equal to its code string.

- The list is empty when nothing applies. It has no duplicates and follows the order of the table
  below, so equal results give equal lists.
- In JSON each flag is its code string.
- The free-text `warning` / `warnings` / `fit_warnings` stay as they were. They are for people; the
  codes are for programs.
- Codes and severities change only in a major version. New codes can appear in a minor version.

Each code has one fixed severity:

- **gating**: the data cannot support a conclusion until the problem is explained. Check
  `RiskFlag.is_gating`, or membership of `foe.core.models.GATING_FLAGS`.
- **diagnostic**: the result stands, but read it with the flag in mind.

## Codes

| Code | Severity | Set on | When | What to do |
|---|---|---|---|---|
| `srm_detected` | gating | `SRMEngine.calculate_chi_squared` | the observed traffic split differs from the expected one (χ² goodness of fit, p < alpha, default 0.01) | Find and fix the cause of the mismatch before reading any metric of the test. |
| `insufficient_variance` | diagnostic | `FrequentistResult` | both arms at 0% or 100% conversion, so the unpooled standard error is 0; the score test then gives p = 1 for identical arms, and its intervals stay defined | Prefer `BoschlooEngine` (exact) for counts this extreme. |
| `sparse_conversions` | diagnostic | `FrequentistResult`, `GroupSequentialTrajectory` | an arm has fewer than 5 conversions or 5 non-conversions (for a trajectory: at its last look), where the normal approximation is suspect | Prefer `BoschlooEngine` for a fixed-horizon test, or collect more data. |
| `relative_interval_undefined` | diagnostic | `BoschlooResult`, Lin's adjustment | the relative lift exists but has no interval (`ci_relative` is None): the challenger has no conversions (Boschloo's MOVER interval), or Lin's standard error is undefined. `run_synthesis`'s score interval is defined whenever the control has a conversion | Report the absolute difference and `ci_diff`. |
| `relative_interval_unbounded` | diagnostic | same | `ci_relative` is (-inf, inf): the control mean is too imprecise to bound a ratio (Fieller's interval of Lin's adjustment) | Report the absolute difference, or collect more control data. |
| `control_inferred` | diagnostic | Lin's adjustment | `control_label` was omitted, so the alphabetically first label was used as the control | Pass `control_label` explicitly. |
| `high_false_positive_risk` | diagnostic | `DecisionRiskResult` | the false-positive risk at the observed p-value (`fpr_at_p`) is above 0.20 | Treat the win as provisional: replicate it or collect more data. |
| `fixed_horizon_peeking` | diagnostic | `FrequentistResult`, `BoschlooResult`, Lin's adjustment, `ContinuousMetricResult` | a `look_id` was given: the data are being analyzed more than once, and a fixed-horizon p-value and interval do not keep their error rate under repeated looks | Use the sequential or group-sequential engine for repeated looks, or drop `look_id` for the single pre-planned analysis. |
| `segment_srm_detected` | diagnostic | rows of `SRMEngine.diagnose_segments` | that segment's traffic split differs from the expected one. Segments are tested without a multiple-testing correction, so some fail by chance | Use it to locate the cause of an overall SRM, not as a verdict on its own. |
| `primary_test_failed` | diagnostic | `ContinuousMetricResult` | the global test (Gamma test of means or Negative Binomial fit) could not be computed and was reported as non-significant | Do not read the p-value as evidence; see `warnings` for the cause. |
| `secondary_test_failed` | diagnostic | `ContinuousMetricResult` | the distribution test, the two-part spend-per-buyer test or a post-hoc could not be computed | The primary result stands; the missing part is listed in `warnings`. |
| `rank_test_fallback` | diagnostic | `ContinuousMetricResult` | a rank test replaced the test of means (too few rows to test normality, or Welch's ANOVA failed). It compares typical values, not means | Do not report a winner on the mean (revenue per visitor, order value). |
| `poor_distribution_fit` | diagnostic | `ContinuousMetricResult` | Gamma route: a variant's positive values fit the Gamma distribution poorly (Kolmogorov-Smirnov p < 0.05) | The test of means stays valid; the distribution test does not. |
| `posthoc_not_run` | diagnostic | `ContinuousMetricResult` | the global test is significant with 3+ groups, but no `control_label` was given for the comparisons | Pass `control_label` to get per-variant comparisons. |
| `separation` | diagnostic | each term of `InteractionEngine.run_interaction_analysis` | a variant combination at 0% or 100% conversion (or fitted probabilities numerically 0 or 1): the estimates drift to infinity | Do not read the coefficients or p-values; use `screen_pairwise_interactions`. |
| `not_converged` | diagnostic | each term of `run_interaction_analysis` | the fit stopped at the iteration cap without separation | Treat the estimates as unreliable. |
| `term_not_estimable` | diagnostic | that term of `run_interaction_analysis` | the term's variant combinations have no data, so it was left out of the model | The term has no estimate; the others are unaffected. |
| `continuity_correction_applied` | diagnostic | terms of `InteractionEngine.screen_pairwise_interactions` | a variant combination of the pair is at 0% or 100%, so 0.5 was added to every combination | Treat that pair's estimates with caution. |
