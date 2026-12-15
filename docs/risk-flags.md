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
| `primary_test_failed` | diagnostic | `ContinuousMetricResult` | the global test (the Gamma test of means, or Welch's test on a count KPI) could not be computed and was reported as non-significant | Do not read the p-value as evidence; see `warnings` for the cause. |
| `secondary_test_failed` | diagnostic | `ContinuousMetricResult` | the distribution test, the two-part spend-per-buyer test or a post-hoc could not be computed | The primary result stands; the missing part is listed in `warnings`. |
| `rank_test_fallback` | diagnostic | `ContinuousMetricResult` | a rank test replaced the test of means (too few rows to test normality, or Welch's ANOVA failed). It compares typical values, not means | Do not report a winner on the mean (revenue per visitor, order value). |
| `poor_distribution_fit` | diagnostic | `ContinuousMetricResult` | Gamma route: a variant's positive values fit the Gamma distribution poorly (Kolmogorov-Smirnov p < 0.05) | The test of means stays valid; the distribution test does not. |
| `posthoc_not_run` | diagnostic | `ContinuousMetricResult` | the global test is significant with 3+ groups, but no `control_label` was given for the comparisons | Pass `control_label` to get per-variant comparisons. |
| `separation` | diagnostic | each term of `InteractionEngine.run_interaction_analysis` | a variant combination at 0% or 100% conversion (or fitted probabilities numerically 0 or 1): the estimates drift to infinity | Do not read the coefficients or p-values; use `screen_pairwise_interactions`. |
| `not_converged` | diagnostic | each term of `run_interaction_analysis` | the fit stopped at the iteration cap without separation | Treat the estimates as unreliable. |
| `term_not_estimable` | diagnostic | that term of `run_interaction_analysis` | the term's variant combinations have no data, so it was left out of the model | The term has no estimate; the others are unaffected. |
| `continuity_correction_applied` | diagnostic | terms of `InteractionEngine.screen_pairwise_interactions` | a variant combination of the pair is at 0% or 100%, so 0.5 was added to every combination | Treat that pair's estimates with caution. |

## What no flag can catch: heavy tails in tests of means

No code is raised for this, because the data cannot show it. A test of means on heavy-tailed
values (revenue, order value) needs the arms' means to be nearly normal. When most of an arm's
mean comes from rare large values that the sample mostly does not contain, no test that uses the
sample alone keeps its error rate (Bahadur and Savage 1956), and nothing in the sample reveals it.
`ContinuousMetricEngine.run_comparison_suite` handles the case it can model: on the heuristic
route, non-normal data whose positive values look lognormal get a lognormal test of means. The
rest is measured by the calibration suite, at a nominal 5%, with equal means:

| Data | Route | False positives |
|---|---|---|
| lognormal, equal arm sizes and shapes | heuristic | 3.9%–5.3% |
| lognormal, equal arm sizes and shapes | Gamma | up to 14% with 50-row arms at σ 1.5; close to 5% with light tails |
| lognormal, arms differing in size or shape (σ up to 1.5) | heuristic (lognormal test where the check passes) | up to 7.1% with 12-row arms, up to 5.9% per visitor at 2,000 and 500 visitors |
| lognormal, arms differing in size or shape | Gamma | up to 31% with 12-row arms; per visitor 12.7% at 2,000 and 500 visitors, 7.3% at 40,000 and 10,000, 5.9% at 160,000 and 40,000 |
| Lomax (a Pareto tail; shape up to 0.4) | heuristic | up to 14.0% |
| Lomax | Gamma | up to 16.5% |
| lognormal (σ 1 and 1.5), covariate-adjusted, arms of equal size | `run_lin_adjustment` | at most 5.1% |
| lognormal (σ 1 and 1.5), covariate-adjusted, arms 1 : 4 | `run_lin_adjustment` | up to 8.4% at 200 and 50 rows, 8.0% at 1,000 and 250 |

The error is largest when the smaller arm has the heavier tail, and shrinks as the arms grow; the
Gamma route also errs with equal arms when they are small and the tail is heavy. To
limit it: plan arms of similar size, prefer the heuristic route for revenue, and with few buyers
per arm (tens) treat a significant result on a revenue mean as provisional. The rates per design
are in the [derivation note](dev/derivations/continuous-means.md), §4.6.

## Lin's adjustment with arms of unequal size

No code is raised for this yet. `run_lin_adjustment` tests with an HC3 standard error and a normal
reference. With arms of equal size it keeps its error rate. With unequal arms the statistic is
skewed: on conversions it rejects too often in the direction "the smaller arm is lower", and its
intervals miss on that side. At a nominal 5% the false-positive rate for that direction is 19.6%
with 0.5 expected conversions in the smaller arm, 12.3% with 2.5 and 7.6% with 12.5. When a
variant changes how the outcome depends on the covariate, `ci` also undercovers the effect in the
population. A fix is planned (roadmap C1.13). Until then, plan arms of equal size for a
covariate-adjusted analysis of conversions, or analyse conversion counts with `run_synthesis`,
which corrects for the skew. The rates per design are in the
[calibration note](dev/design/calibration-gate.md), §9.

## Bayesian decision rules

No code is raised for this yet. `BayesianEngine` calls a challenger a "Strong Winner" when
`prob_beat_control` is at least 0.95. When the arms do not differ, with the flat prior and arms of
equal size, that happens in at most 5% of experiments. Three cases go beyond that:

| Case | "Strong Winner" when nothing changed |
|---|---|
| Flat prior, challenger with a quarter of the control's visitors, 1% base rate | 8.4% at 50 and 200 visitors, 6.2% at 250 and 1,000, 6.0% at 1,250 and 5,000 |
| Informed prior (`get_informed_beta_prior`, 10,000 pseudo-observations at 3%), true rate 2.7%, 1 : 4 split | 10% at 12,500 and 50,000 visitors; at a true 2%, 80% at 5,000 and 20,000 |
| Three challengers, flat prior, equal arms | 11–12% that at least one is called a "Strong Winner" |
| Lift prior +20% / narrow | 13–100%: the prior alone is above 0.95 |

Every arm gets the same Beta prior, and the arm with fewer visitors is pulled further towards the
prior's mean, so the smaller arm wins too often when that mean is far from the true rate. A fix is
planned (roadmap C1.15). Until then, plan arms of equal size for a Bayesian analysis, especially
with an informed prior, check `prior_prob_positive_lift` before reading a result under a lift
prior, and with several challengers read `prob_being_best` rather than each challenger's
`prob_beat_control`. `run_monetary_projection` also says "Asymmetric Bet" in 21–32% of experiments
with no difference: the upside-to-risk ratio is a statement about the posterior, not an error
rate. The rates per design are in the [calibration note](dev/design/calibration-gate.md), §10.
