# Changelog

## Unreleased

Not yet released: see the fragments in `changes/` (one per pull request), which become the next
release section.

## 3.10.0 (2026-12-31)

A minor release: no public field, function or flag code is removed or renamed, and
`schema_version` stays "1". Results and analysis plans saved by 3.9.0 still load, and the plans
keep their hash. The same call on a conversion rate gives the same numbers as in 3.9.0.

- **Revenue per visitor can be the primary metric.** `analyze(values=...)` decides on a mean per
  visitor from sums per variant, with the fixed-horizon, Bayesian, sequential and group-sequential
  methods.
- **Check the setup before trusting a result.** `aa_check` reads an A/A test, `check_units` and
  `check_unit_counts` find users in several variants, and `analyze(validate_only=True)` checks a call
  without showing its outcome.

Two things to act on:

- **Split revenue tests equally, and know the limit.** With equal arms the sequential tests of a mean
  can still exceed their nominal level when one arm's spend has a heavier tail. The documentation of
  3.9.0 said otherwise.
- **A relative guardrail or secondary metric in a group-sequential test needs a control with a
  positive mean.** With more refunds than sales the guardrail is now refused; use
  `scale="difference"`.

New flags: `blank_outcome_imbalance` (gating), `cross_arm_units`, `duplicate_units`,
`blank_unit_ids` and `resampled_rate_above_alpha`. They appear in the results of the new checks only.

### Added: check an A/A test in one call

`foe.analysis.aa_check(rows, variant_col, metrics, unit_col)` reads the rows of an A/A test, two
identical variants run by the testing tool, or with `period="pre_period"` those from before an
experiment. The `AACheck` it returns holds:

- `status`: `problem_found` for a fault in the setup (a sample ratio mismatch, values missing more often
  in one variant, or, in an A/A test, users in several variants), `difference_found` when only a metric
  differs, which chance does in 5% of correct setups, or `no_problem_found`;
- `units`, the result of `check_units`, and `srm`, the sample ratio check;
- `smallest_detectable_loss`, the smallest share of one variant's users whose loss would be found with
  80% power;
- `metrics`, every metric per user against the control, with Holm's correction;
- with `resamples=2000`, `resampling`: how often the test on each metric finds a difference when the
  users are assigned at random. `resample_per="row"` shows the same for a test that takes orders as
  independent.

Name the metrics in which a missing value means that nothing happened, such as revenue without an order,
in `zero_if_missing`. New diagnostic flag: `resampled_rate_above_alpha`.

### Added: revenue per visitor as the primary of `analyze()`

`analyze(values=[...])` decides on a mean per visitor instead of the conversion rate. Give one
`ArmValues` (or dict) per variant with the sum and the sum of squares of the visitors' totals and,
for the lognormal test, four sums of logs; `conversions` is then the number of visitors with a
positive total. The SRM check, recommendation, sensitivity checks, ROPE, secondaries, guardrails and
plan work as for a conversion primary.

- Methods: `fixed` (`MeanTestResult`: the lognormal test of means when every variant looks lognormal,
  Welch's test otherwise) and `bayesian`. `route` in `FixedOptions` and `BayesianOptions` fixes the
  test in advance. `sequential` and `group_sequential` return `SequentialMeanTrajectory` and
  `GroupSequentialMeanTrajectory`, always with Welch's variance. `exact`, `exposure` and `dilution`
  refuse a mean.
- For the sequential methods each look (`SequentialDataPoint`) has the new optional `sum`, `sum_sq`
  and `negative_units`, cumulative to its date; the latest look must equal the variant's `values`.
- New fields, all `null` for a conversion primary: `AnalysisResult.metric_kind`,
  `ArmSummary.total` and `ArmSummary.mean`. `ArmSummary.rate` stays the share of buyers; read the
  effect from `comparisons`.
- `AnalysisPlan.metric_kind="mean"` plans such a test. A call with data of the other kind is refused,
  and so is a `fixed` or `bayesian` one without the sums of logs when the plan leaves the test to the lognormality check.
  Existing plans keep their hash.

### Added: check a call to `analyze()` without its outcome

`analyze(..., validate_only=True)` takes the same arguments and returns an `AnalysisValidation`: the
sample ratio check, the check against the plan, the settings with their `input_hash`, the flags on the
data, the design and the plan, and `passed`, which is false when a flag gates the result. It has no
rate, effect, p-value or interval. It raises exactly when the analysis would, so a call that passes
can be repeated without `validate_only`. The analysis runs inside it, so it takes as long.

### Added: find users in several variants from counts

`foe.analysis.check_unit_counts(seen)` is `check_units` for the units in several variants, from the
number of units per combination of variants (`VariantsSeen`) instead of the rows. Any warehouse can
supply those with one grouped query.

`DataEngine.extract_variants_seen(UnitExtractionParams(...))` runs that query for GA4 in BigQuery and
returns the records. The existing exports keep each user's first exposure and do not show users who
saw several variants. It is a scan of its own; the existing exports do not change.

### Added: check an experiment's rows for units in several variants

`foe.analysis.check_units(rows, unit_col, variant_col, outcome_cols=...)` returns a `UnitCheck`: rows
and units per variant, the units seen per combination of variants, units with several rows, rows
without a unit id, and per outcome column a test of whether it is missing equally often in every
variant. It takes a DataFrame from any source and removes nothing.

New flags: `blank_outcome_imbalance` (gating), `cross_arm_units`, `duplicate_units` (with
`one_row_per_unit=True`) and `blank_unit_ids`. Name only outcome columns in which a missing value
means unknown: where it means that nothing happened, such as revenue without an order, a real effect
is reported as a fault.

### Added: a test of revenue per visitor from sums

`ContinuousMetricEngine.mean_test_from_sums` tests each challenger's mean per visitor against the
control's from sums per variant (`MeanSums`), so a revenue test needs no row-level data. It returns
one `MeanTestResult` per challenger, with the means, the difference and the relative lift with
intervals at the corrected level (Bonferroni), the p-value and a conclusion.

With the four sums of logs it takes the lognormal test of means when every variant's positive totals
look lognormal, and Welch's test otherwise; without them it is always Welch's test. `route` and
`route_reason` say which test ran and why, and `route=` fixes one in advance. `MeanSums.from_values`
builds the sums from one value per visitor, and sums that no data can produce are refused.

With unequal variants and a heavy tail that is not lognormal the test finds the smaller variant
worse too often (up to 7.6% false positives at a nominal 5% in our calibration). Split revenue tests
equally.

### Fixed: documentation: equal arms alone do not keep the level of the sequential tests of a mean

The documentation said that `process_mean_trajectory` keeps its false-positive rate with equal arms.
That holds when the arms' tails are equal too. With the same mean but a heavier lognormal tail in one
arm, at 200 visitors per arm and day, the calibration suite measures 7.6% for the mixture sequential
test and 10.6% for the group-sequential test at a nominal 5%, falling as the volume grows. The
results do not change.

### Fixed: group-sequential: no relative effect when the control's mean is not positive

A group-sequential result for a mean, read by `analyze()` as a secondary metric or a guardrail on the
relative scale, no longer uses its relative interval when the control's mean is zero or negative (more
refunds than sales): a relative lift has no direction there. A relative guardrail is refused; use
`scale="difference"`. The sequential engines' own results do not change.

## 3.9.0 (2026-12-29)

A minor release: no public field, function or flag code is removed or renamed, and
`schema_version` stays "1". Results and analysis plans saved by 3.8.0 still load, and the plans
keep their hash. Four things to act on:

- **Three or more variants: results move slightly.** The fixed-horizon test, Lin's adjustment and
  decision risk use Dunnett's test instead of Šidák's correction, so a comparison near the
  threshold can become significant. Planned sample sizes for conversion metrics are 2–3% smaller.
  With two variants nothing changes.
- **Regression adjustment keeps users without a covariate value.** The same call gives other
  numbers on such data; `missing="drop"` gives the earlier ones.
- **Read `method` on `mean_comparisons`.** The rows now come from every test of means, not only
  from the lognormal and delta-method tests. Passed on to `run_business_case`, they also set its
  range, so `interval_method` can be "welch", "pooled" or "gamma" where it was "delta".
- **Accept `rule_version` "4"** in recommendations. Without guardrails or a region of practical
  equivalence the recommended action follows the same rule as before.

New in `analyze()`: secondary metrics with a correction across metrics and a gate behind the
primary, guardrails with a non-inferiority margin, a region of practical equivalence, the effect on
the users who received the change, and triggered analysis with the site-wide effect. New in
`run_lin_adjustment`: several covariates. New gating flags: `trigger_imbalance`,
`covariate_imbalance` and `covariate_leakage_suspected`. The primary metric of `analyze()` is still a
conversion rate; revenue can be a secondary metric or a guardrail.

### Changed: Dunnett's test replaces Šidák across challengers in the fixed-horizon test

With three or more variants, the fixed-horizon score test (`FrequentistEngine.run_synthesis`,
and `analyze()` with the fixed method), Lin's regression adjustment (`run_lin_adjustment`) and
decision risk (`assess_result_risk`) now set the per-comparison level by Dunnett's single-step
test instead of Šidák's correction. Every challenger is compared with the same control, so the
comparisons are positively correlated; Šidák ignores that and holds the family's error below
its level (4.4% instead of 5% with four equal arms). Dunnett's test uses the correlation, which
follows from the arms' sizes, and holds the family's error at the level.

What changes for the same call:

- `analysis_settings.alpha_per_comparison` is slightly larger (0.0146 instead of 0.0127 with four
  equal challengers at 5%), and `analysis_settings.correction` is `"dunnett"`, a new value of
  `Correction`;
- intervals are at one minus that level, and are Dunnett's simultaneous intervals, a little
  narrower than before;
- a comparison near the old threshold can become significant, and the power at a planned effect
  is up to about two points higher.

With two variants nothing changes. The exact test (`BoschlooEngine`) and the group-sequential
tests keep Šidák, and the mixture sequential test and the continuous engine keep Bonferroni.
The new `apply_dunnett(alpha, sizes, alternative)` in `foe.frequentist` gives the level for
planned or observed arm sizes; `apply_sidak` stays.

The pre-test planner follows the analysis. With three or more variants, the conversion-metric
planner (`calculate_fixed_sample_size`, `calculate_mde_table`, and `calculate_mde_from_forecast`
without `kpi_cv`) now plans at Dunnett's level for equal arms, so planned sample sizes are slightly
smaller (about 2% with two equal challengers and 3% with four, at 5% and 80% power). The continuous planner keeps Bonferroni's
level, as the continuous engine does. `get_z_alpha` in `foe.pretest.core` gains `allocation` and
`correction` (`"dunnett"`, the default, or `"bonferroni"`).

### Changed: the recommendation checks guardrails and the ROPE (rule_version "4")

With guardrails in `analyze()`, `recommend()` applies them to every challenger the primary does
not already hold back:

- a guardrail shown to have regressed turns the action into `do_not_ship`, or
  `stop_and_rollback` under a sequential or group-sequential method, with the guardrail's upper
  interval end as evidence;
- a `ship` with an inconclusive guardrail becomes `continue_collecting_data`, with the
  guardrail's lower interval end as evidence;
- a `ship` with every guardrail non-inferior stays a `ship`, and its rationale says so.

With a region of practical equivalence (`analyze(rope=...)`), applied before the guardrails:

- a `ship` whose interval lies inside the ROPE becomes `do_not_ship`: significant, but too small
  to matter;
- a `do_not_ship` or `continue_collecting_data` inside the ROPE becomes `do_not_ship`, with
  "practically equivalent to the control" instead of "no benefit was shown";
- `above_rope` is reported in the rationale and the evidence, not required for a ship.

`Recommendation.rule_version` is now "4", and `EvidenceKind` gains `guardrail_ci_low`,
`guardrail_ci_high`, `rope_ci_low` and `rope_ci_high`. Without guardrails or a ROPE the
recommendation is unchanged; code that compares `rule_version` with "3" needs to accept "4".

### Changed: each challenger's mean against the control's on every route that tests means

With a `control_label`, `ContinuousMetricResult.mean_comparisons` now has a row per challenger on
every route that tests means, not only on the lognormal and delta-method routes:

- `method` "welch" (Welch's ANOVA, and Welch's test on counts), "pooled" (the standard ANOVA) and
  "gamma" (the Gamma family) join "lognormal" and "delta". Code that took any row to be the
  lognormal test's should read `method`.
- `MeanComparison.p_value` is new on every row: the two-sided p-value of that challenger, not
  adjusted for the number of challengers. With two variants it is the result's own.
- The ratio interval is Fieller's on the "welch" and "pooled" rows; when it has no bound,
  `relative_interval_unbounded` is set. On the "gamma" rows it comes from the test, and the
  difference interval is the delta method's.
- `mean_comparisons` stays None without a `control_label`, and when a rank test replaced the test
  of means.
- A `control_label` that is not one of the variants is refused on these routes too, as it already
  was on the lognormal route.

`run_business_case(mean_comparisons=...)` takes the new rows as well; its range is then the test's
own interval, with the row's `method` in `interval_method`. P-values and conclusions of
`run_comparison_suite` are unchanged.

### Changed: regression adjustment keeps rows with a missing covariate value

`FrequentistEngine.run_lin_adjustment` used to leave out every row without a covariate value. It now
keeps them by default (`missing="indicator"`): the missing value is set to 0 and a "<column> missing"
indicator joins the covariates.

Who is affected: calls on data where some users have no covariate value, for example new users
without a pre-period. The same call then gives a different effect, standard error, interval and
p-value, for all the users instead of only those with a covariate value. The standard error can go
either way: there are more rows, but the covariate explains nothing for the added ones.

What to do: nothing if the effect on all users is what you want. Pass `missing="drop"` for the
earlier numbers. Re-run an earlier analysis before comparing it with a new one. Without missing
covariate values the effect, standard error and p-value are unchanged.

The same call can also return the new gating flags `covariate_imbalance` and
`covariate_leakage_suspected`, with or without missing values.

### Added: the effect on the users who received the change (non-compliance)

When some assigned users never meet the change (a page they never reach, a component that does
not load), the comparison of all assigned users understates what the change does to the users
who see it. `analyze()` takes the exposure counts and reports that effect:

- `exposure=Exposure(exposed=[...], exposed_conversions=[...])`: per arm, the assigned users
  who received the change and their conversions (0 exposed in the control when it cannot
  receive the change).
- `AnalysisResult.complier_effect` (`ComplierEffect`): per challenger a `ComplierEstimate` with
  the effect on the compliers (the users exposed because of their assignment): `estimate`
  (absolute: the difference of conversion rates over the difference of exposure rates),
  `estimate_relative`, the compliers' estimated conversion rates with and without the change,
  `complier_share`, `first_stage_f`, and the delta-method `wald_se` for reference.
- The intervals `ci` and `ci_relative` invert the test of each effect at the primary's
  per-comparison level (Dunnett's across challengers), so they stay valid however few users are
  exposed. When the exposure difference is too uncertain to bound them they are (-inf, inf)
  (`ci_bounded`, `ci_relative_bounded` false), with the new diagnostic flag `weak_instrument`
  for the absolute interval and `relative_interval_unbounded` for the relative one.
- The test of no effect is the primary's test of all assigned users: `p_value` is the
  comparison's, and the decision, the recommendation and the gate to secondary metrics do not
  change.

Valid under random assignment, no effect of assignment on users who are not exposed, and nobody
exposed in the control who would not be exposed in a challenger (automatic when the control
cannot receive the change). Only with the `fixed` and `exact` methods. `AnalysisPlan` gains
`exposure` (true when the analysis is planned); an exposure analysis a plan does not declare adds
`options_changed`.

### Added: secondary and guardrail metrics, with corrections across metrics

`analyze()` takes the results of other metrics of the same experiment next to the primary:

- `secondary={"name": result, ...}` reports each secondary metric as a `SecondaryMetric` in
  `AnalysisResult.secondary`: one `MetricEffect` per challenger (estimate, interval, its one-sided
  level `alpha_side`, p-value), and the p-values adjusted over every (metric, challenger) pair as
  one family. `metric_correction` picks the correction: `"holm"` (the default; familywise error
  under any dependence), `"benjamini_hochberg"` (false discovery rate for independent or positively
  dependent metrics), `"benjamini_yekutieli"` (false discovery rate under any dependence),
  `"e_bh"` (for mixture sequential results: Benjamini-Hochberg on 1/e, valid under any dependence
  and at any stop) or `"none"`. `significant` is the adjusted value at most the primary's alpha.
  A Bayesian result is reported untested (no adjusted value).
- `metric_gate` sets how the secondaries depend on the primary. With `"serial"`, the default, the
  secondary family is tested only when the primary rejects for every challenger; otherwise every
  secondary keeps its adjusted p-values but none is significant, and `SecondaryMetric.gated` is
  true. The familywise error over the primary and the secondaries then stays at alpha, with no
  further correction. With `"none"` the secondaries are tested whatever the primary shows. A
  Bayesian primary has no test, so its default is `"none"`, and `"serial"` is refused with it.
  Guardrails and ROPE statuses are never gated.
- `guardrails={"name": result, ...}` judges each guardrail by its interval against a margin m:
  `non_inferior` when the interval's lower end lies above −m, `regressed` when its upper end
  lies below −m, otherwise `inconclusive`, with `harm_shown` when the upper end lies below 0. A
  `GuardrailMetric` per guardrail lands in `AnalysisResult.guardrails`. Guardrails are not
  corrected among themselves: each must hold on its own, so a correction would only loosen the
  rule.
- `metrics=[MetricSpec(...)]` gives each metric its role (`secondary` or `guardrail`), its
  direction (`higher_is_better`, the default, or `lower_is_better`: refunds, bounces, latency;
  the effect is then turned around so that a positive value is good), the scale of its effect
  (`relative`, the default, or `difference`) and a guardrail's `margin`, required for a
  guardrail.

A result can be any engine's: `analyze()`'s own `AnalysisResult`, a list of fixed, exact,
sequential or group-sequential comparisons, a `ContinuousMetricResult` run with a `control_label`
(each challenger's own p-value and intervals, on every route that tests means), or a list of `MetricEffect` built by hand. A result analysed at a higher alpha than
the primary, a one-sided secondary, a relative effect on a mean whose control is not positive, and a
guardrail without an interval or from a Bayesian result are refused.

`AnalysisPlan` gains `metrics`, `metric_correction` and `metric_gate`, so the roles, directions, margins and
correction are fixed before the data come in. A metric analysed but not in the plan is recorded as
a deviation with `metric_added_post_hoc`; a spec or correction that differs from the plan's is
refused. Plans without these fields keep their hash.

`foe.stats.multiple_testing` gains `holm`, `benjamini_yekutieli` and `e_bh` next to
`benjamini_hochberg`, and `Correction` gains `holm`, `benjamini_yekutieli` and `e_bh`.
`AnalysisSettings` echoes `metric_correction`, `metric_gate` and `guardrail_alpha`. A new diagnostic flag,
`guardrail_inconclusive`, marks a result with an inconclusive guardrail.

### Added: regression adjustment with several covariates

`FrequentistEngine.run_lin_adjustment` adjusts for several covariates at once: pre-period
metrics, user attributes fixed at entry, or a prediction of the outcome from a model trained
without the experiment's data (CUPAC).

- `pre_period_kpi` takes one column name or a list. Each challenger's effect is Lin's
  interacted-regression estimate at the covariate means, with the HC3 standard error plus the
  variance of the covariate means, so the interval covers the effect in the population when the
  change alters how the outcome depends on the covariates. Binary outcomes keep the
  skewness-corrected score test and its intervals, now with any number of covariates.
- `missing="indicator"` (the default): a missing covariate value is set to 0 and a
  "<column> missing" indicator joins the covariates, so users without pre-period data stay in
  the analysis. `missing="drop"` keeps the earlier behaviour of leaving those rows out.
- `LinAdjustmentRow` gains `covariates` (with the indicators), `variance_ratio` (the adjusted
  test's variance over the unadjusted one's: below 1 the adjustment gained precision) and
  `covariate_imbalance_p_value`.
- New gating flag `covariate_imbalance`: the covariates' means differ across the arms
  (Mahalanobis distance with the covariance of all rows, p < 0.001), so a covariate was probably
  measured after assignment. New gating flag `covariate_leakage_suspected`: a covariate equals
  the outcome in an arm, or the covariates explain 99% of the outcome's variance in the control.
  New diagnostic flag `many_covariates`: more covariates than the square root of the smallest
  arm's rows minus 1.
- Known limit: on binary outcomes with skewed or strongly predictive covariates at a low
  conversion rate, the score test is conservative and can have less power than no adjustment
  (`variance_ratio` above 1). The single-covariate test has the same limit. Tracked as roadmap
  C3.1b.

### Added: a region of practical equivalence (ROPE) for the primary and the secondary metrics

`analyze(rope=RopeSettings(low=-0.02, high=0.02))` sets the effects that are too small to matter,
on the relative lift (the default) or on the difference (`scale="difference"`), with
`low < 0 < high`. `AnalysisResult.rope` gives each challenger's effect and one of four statuses,
from the interval its method reports:

- `above_rope`: the interval lies above the ROPE, so the effect is larger than any negligible one;
- `below_rope`: the interval lies below it;
- `inside`: the interval lies within it, so the challenger is practically equivalent to the
  control (equivalence by two one-sided tests at the interval's one-sided level, `rope.alpha`);
- `inconclusive`: none of these at this sample, which is the usual answer: on a 3% rate with no true
  change, a ±2% relative ROPE gives `inside` in about 40% of experiments at a million visitors an
  arm.

Every method of `analyze()` has a status: the fixed and exact intervals, the always-valid interval
of the mixture sequential test (on the difference scale only, the scale it has an interval on),
the repeated interval of the group-sequential test, and, for the Bayesian method, the new
equal-tailed posterior interval. A secondary metric takes its own ROPE in its `MetricSpec`
(`rope=...`, on the metric's scale) and reports `rope_status`. `AnalysisPlan.rope` fixes the ROPE
before the data; a ROPE given with a plan that has none is recorded as a deviation with
`options_changed`, and one that differs from the plan's is refused.

`BayesianResult` gains `ci_diff` and `ci_relative`, the equal-tailed posterior intervals of the
difference and of the relative lift, with `ci_tail` (1 − 0.95^(1/k) for k challengers, the tail
of the recommendation's level) in each tail, from `run_probability_analysis` and
`run_mean_analysis`. A Bayesian result can be a secondary metric with an interval but is still
refused as a guardrail. `foe.core.models.methods` now holds `BAYES_FAMILY_LEVEL` and
`bayes_level`, still importable from `foe.analysis.recommend`.

### Added: triggered analysis, reported for all assigned users (dilution)

When only some assigned users reach the changed part of the product, analysing just those users
(the triggered users) gives a sharper test, but its effect is not the effect on the whole
population. `analyze()` takes the assigned users' counts and reports both:

- Pass the triggered users' counts as `visitors` and `conversions`, and
  `dilution=Dilution(visitors=[...], conversions=[...])` with every assigned user per arm. The
  primary method runs on the triggered users; the decision is that test's.
- `AnalysisResult.dilution` (`DilutedEffect`): the share triggered per arm, the chi-square test
  that it is the same in every arm (`imbalance_statistic`, `imbalance_p_value` at
  `imbalance_alpha` = 0.01), and per challenger a `DilutedEstimate`: the site-wide effect
  `estimate` (the triggered users' difference times the share triggered of the pair), its `se`
  and `ci`, `estimate_relative` (over the control's rate among all its assigned users) with a
  Fieller interval `ci_relative`, and the untriggered users' difference with its two-sided score
  test (`complement_effect`, `complement_p_value`). Intervals are at the primary's per-comparison
  level (Dunnett's across challengers), one-sided for `greater` and `less`.
- The sample-ratio check runs on the assigned users, not the triggered ones.
- New gating flag `trigger_imbalance`: the share triggered differs across arms, so the change
  moved who triggers and the triggered groups are no longer comparable; the recommendation is
  `investigate_data_quality`. New diagnostic flag `trigger_complement_effect`: the untriggered
  users differ at the primary's level, so the trigger may miss users the change reaches.
  `relative_interval_unbounded` also covers the relative site-wide interval.

Only with the `fixed` and `exact` methods. `AnalysisPlan` gains `trigger` (true when a triggered
analysis is planned); one a plan does not declare adds `options_changed`.

## 3.8.0 (2026-12-24)

A minor release: no public field, function or flag code is removed or renamed, and
`schema_version` stays "1". Results saved by 3.7.0 still load. Three things to act on:

- **Revenue tests at every look: plan equal splits.** The new sequential tests of means hold the
  level with equal arms, but with heavy-tailed revenue and a small challenger arm they reject in
  up to 27% of experiments at a nominal 5%. The Bayesian model for means is likewise at 7–10% on
  one side with a quarter of the visitors in the challenger.
- **Read the always-valid or repeated p-value after repeated looks,** not a fixed-horizon p-value
  of the counts so far; the sequential results now carry them, and the recommendation cites them.
- **Per order, the Bayesian model for means takes every order as independent** and flags
  `orders_not_clustered`: analyse revenue per visitor when buyers can order more than once.

New: sequential and group-sequential tests of means and ratio metrics
(`process_mean_trajectory`), with regression adjustment on a pre-period covariate, and a Bayesian
model for means (`BayesianEngine.run_mean_analysis`). Fixed: `DataEngine` without a project can
list projects, and the group-sequential boundary at very early looks.

### Added: sequential tests and a Bayesian model for means and ratio metrics

`SequentialEngine.process_mean_trajectory` (mixture sequential test) and
`GSDEngine.process_mean_trajectory` (group-sequential test) test revenue per visitor, or a ratio
of totals such as revenue per order, at every look, as the conversion engines do for rates. They
take cumulative sums per arm and date: `units`, `sum` and `sum_sq` for a mean per unit, plus
`sum_denominator`, `sum_denominator_sq` and `sum_cross` for a ratio. The sums of squares must be
over each unit's total to date, not over daily values. The variance is Welch's per arm (the
delta-method variance for a ratio), not pooled, so arms with different spreads keep the level.

- The mixture test takes `mde`, an absolute difference in the metric's unit (tau = mde²), and
  reports the always-valid p-value and interval; the interval has a closed form and excludes 0
  exactly when the test crosses. The group-sequential test reports the repeated p-value and
  repeated intervals for the difference and for the relative lift (Fieller's).
- New models `SequentialMeanLook`, `SequentialMeanTrajectory`, `GroupSequentialMeanLook` and
  `GroupSequentialMeanTrajectory` carry the sums, each arm's estimate, the difference and its
  variance; their JSON schemas are in `foe.schemas`. `analysis_settings` gains `mde` and
  `metric_kind` ("mean" or "ratio"). `insufficient_variance` is raised when no look has a
  variance.
- With equal arms the false-positive rate stays at most 2.4% (mixture test) and 5.4%
  (group-sequential) on lognormal and Pareto-tailed revenue. With unequal arms and heavy tails it
  does not: up to 27% at a nominal 5% when the smaller arm has the heavier tail and few visitors
  a day. The risk-flags page lists the rates; plan revenue tests with equal splits.

- With a pre-period covariate W per unit (revenue before the test), both tests take three more
  cumulative sums per arm, `sum_covariate`, `sum_covariate_sq` and `sum_covariate_cross` (W times
  the unit's value to date), and test the difference in means adjusted by Lin's interacted
  regression: each arm its own slope, the means compared at the covariate mean of both arms, and
  the variance with the term for the covariate mean that `run_lin_adjustment` also has.
  `metric_kind` is then "adjusted_mean", and the looks carry the covariate sums. The adjustment
  keeps both tests' false-positive rates (within 0.6 points of the unadjusted test on the same
  data) and lowers the variance by up to a quarter when past revenue predicts test revenue well.
  A ratio metric with a covariate is not supported.

`BayesianEngine.run_mean_analysis` gives the Bayesian probabilities for a mean, as
`run_probability_analysis` does for conversion rates: `prob_beat_control`, `prob_being_best`,
`expected_uplift` and `expected_loss` in the metric's unit, with their Monte Carlo standard
errors. It takes rows (one per visitor or per order), and `run_mean_analysis_from_sums` takes
nine sums per arm instead (`units`, `positive_units`, `negative_units`, `sum`, `sum_sq` and the
sums of the first four powers of the log of each positive value), which a query can compute.

- When every arm's positive values look lognormal (the check the continuous engine already
  uses), the model is a hurdle model on their logs: the share of buyers times the lognormal mean
  of their spend. Otherwise the values are modelled as normal. `BayesianResult.route` and
  `analysis_settings.route` say which ("lognormal" or "normal").
- Each arm gets the reference prior unless a `NormalInverseGammaPrior` is given, together with
  the route whose scale it is on. The lift prior on the log of the ratio of the means is the
  default N(0, 1) or the caller's, as for conversions.
- With P(beat control) at least 0.95 or at most 0.05 read as a call, each side stays between
  2.5% and 5.8% on lognormal revenue under equal means, with equal arms or a quarter of the
  visitors in the challenger. On heavy tails that are not lognormal, the model on the values holds
  with equal arms but reaches 7–10% on one side with a quarter of the visitors in the challenger.
- Per order, every order counts as an independent unit and the result carries
  `orders_not_clustered`. Analyse per visitor when buyers can order more than once.

`analyze()` still analyses one conversion metric.

### Added: p-values and confidence intervals that stay valid after repeated looks

The sequential tests now report p-values and confidence intervals that hold however often the
caller looks, so the fixed-horizon numbers of the counts so far (which are wrong after repeated
looks) are no longer needed.

- mSPRT (`SequentialEngine.process_test_trajectory`): each `SequentialLook` gains
  `always_valid_p_value`, the running minimum of 1/Λ, and the always-valid interval for the
  difference, `ci_diff_low` and `ci_diff_high` (the likelihood ratio inverted at the restricted
  rates, intersected over the looks). With a fixed baseline (one sample) the interval is for the
  rate minus the baseline.
- Group-sequential (`GSDEngine`): `GroupSequentialTrajectory` gains `repeated_p_value`, the
  smallest α at which the boundaries would have stopped the test, at the stopping look or else
  the last look. Each `GroupSequentialLook` gains the repeated interval for the difference
  (`ci_diff_low`, `ci_diff_high`) and the relative lift (`ci_relative_low`, `ci_relative_high`),
  from the skewness-corrected score at that look's boundary; one-sided tests leave the other end
  infinite, and rows after the stop repeat the stopping look's interval.
- Each p-value is at or below its level exactly when the test crosses, and each interval then
  excludes 0. The p-values are unadjusted: with several challengers compare them with the
  per-comparison level.
- Calibration: false-positive rates at or below the level at 0.001, 0.01, 0.1 and 0.2 for both
  p-values; non-coverage over all looks at most 2.1% (mSPRT) and 5.3% (group-sequential) at a
  nominal 5%.
- `EvidenceKind` gains `always_valid_p_value` and `repeated_p_value`. The recommendation cites
  them, with the intervals, as evidence and gives the p-value in its rationale; actions are
  unchanged.
- The new fields are optional: results saved before them still load, and `to_arrays` gives NaN.

### Fixed: listing projects without a project set

`DataEngine.from_credentials(credentials)` without a `project` no longer fails when no default
project can be found in the environment. Before, building the engine raised `Project was not
passed and could not be determined from the environment`, often after a delay, so
`list_projects()`, the call you need to pick a project, could not be reached.

The BigQuery client is now built when a method that needs it is first called. `list_projects()`
and `list_datasets(project=...)` work without a project. Queries, dry runs and usage reports on an
engine without a project still need a default project from the environment, and raise a
`RuntimeError` saying to pass `project=` when there is none.

### Fixed: group-sequential boundary at very early looks

`GSDEngine`'s first look took its boundary from 1 − (alpha spent), which loses digits when a look
spends very little: at about 10⁻¹⁴, as an O'Brien–Fleming-type design does at 8% of its planned
visitors, `z_bound` was 7.6759 instead of 7.6761. It now uses the upper-tail quantile directly.
Boundaries move by at most a few parts in 10⁵ and only where |z| would have to be above 6 to
cross, so no decision changes in practice.

## 3.7.0 (2026-12-23)

A minor release: no public field, function or flag code is removed or renamed, and
`schema_version` stays "1". Three things to act on:

- **Revenue per transaction: pass `unit_col`.** Without it, every order is taken as independent,
  and with repeat buyers the test rejects in up to 35% of experiments at a nominal 5%. Such results
  now carry the diagnostic flag `orders_not_clustered`; their numbers are unchanged.
- **Forecasts change for the same call:** yearly terms are chosen from the history, and intervals
  come from 300 posterior draws (seeded). A fit takes seconds instead of a fraction of one;
  `interval_method="map"` keeps the faster, narrower intervals.
- **A fixed or exact plan stopped early is held under any method:** a switched method no longer
  ships before `planned_visitors` (recommendation rule version "3").

New: the delta-method test of ratio metrics (`unit_col`), a lift prior fitted to past experiments
(`estimate_lift_prior`), one-sample and paired tests (`foe.hypothesis`), and a sample size from the
tail of historical data (`PretestEngine.calculate_tail_sample_size`).

### Changed: per-transaction results without a unit column carry orders_not_clustered

`run_comparison_suite` per transaction without `unit_col` now adds the new diagnostic flag
`orders_not_clustered` to `risk_flags`: it takes every order row as an independent unit, which
holds only when buyers' orders are unrelated. The p-values and every other number are unchanged.
Code that expects an empty `risk_flags` on such results sees the new code; with repeat buyers its
p-values and intervals are too narrow, so pass `unit_col` to get the test that allows for them.

### Changed: an early stop of a fixed or exact plan is held whatever method is used

With an analysis plan whose method is fixed or exact, an analysis before `planned_visitors`
now recommends `continue_collecting_data` for every challenger, also when the call uses another
method (Bayesian, mixture sequential or group-sequential). Before, only a fixed or exact
analysis was held, so a plan stopped early and run with another method could ship. In a null
simulation (3% base rate, 20,000 planned visitors per arm) a Bayesian look at half the sample,
with the planned test run otherwise, shipped 6.1% of experiments against 2.6% when the plan
was followed.

- `stopped_before_plan` is now also raised on a mixture sequential or group-sequential result
  when the plan is fixed, exact or Bayesian and the visitors are fewer than planned.
- The hold covers a harmful challenger too: `stop_and_rollback` from a switched method becomes
  `continue_collecting_data`. The rationale keeps the used method's reading, harm included;
  rolling back stays your decision.
- A Bayesian plan keeps the action of the method used, unless that method is fixed or exact.
- Results without a plan, and results that follow their plan, get the same actions as before.
- `rule_version` is "3".

### Changed: forecasts choose their yearly terms from the history, and intervals are sampled and seeded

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

### Added: a lift prior estimated from past experiments

`estimate_lift_prior(past_experiments)` fits the Bayesian engine's lift prior to past experiments
on the same metric. It takes one row of counts per challenger-control comparison (control
conversions, control visitors, challenger conversions, challenger visitors), at least 10 rows,
and returns a `MixtureLiftPrior`: a zero-centred mixture of normals on 22 fixed scales, weighted
to make the past experiments most likely once each one's own noise is taken out. Pass it as
`lift_prior=` to `run_probability_analysis`, `run_monetary_projection` or
`simulate_uplift_distributions`, or in `BayesianOptions` to `analyze()`.

- With the default N(0, 1) prior, reports of "Likely better" (95% or more) are right in only
  0.75–0.91 of experiments when true effects are a few percent or fat-tailed. Under a prior fitted
  on 30 or more past experiments they are right in 0.93–0.98 in those worlds (measured at 50,000
  visitors an arm; tables in `docs/risk-flags.md`).
- Under a `MixtureLiftPrior` the posterior draws come from a mixture of normal approximations to
  the posterior, one per combination of the prior's scales, mixed with 10% of the plain Beta
  posteriors and reweighted. The probabilities match the exact posterior within Monte Carlo error
  even when the data lie far outside the prior (with the Beta posteriors alone they were off by up
  to 0.69), and they no longer depend on the order of the arms.
- The engine adds draws while `prob_beat_control_mc_se` is above 0.005, up to ten times
  `n_samples`; with a fitted prior one batch is nearly always enough. The result's `n_samples` is
  the number of draws used. Nothing changes for calls with a normal `LiftPrior` or none.
- `LiftPriorSettings` (the settings echo and `BayesianOptions.lift_prior`) gains optional
  `scales` and `weights`. For a mixture, `mean_log_lift` is 0 and `std_log_lift` is the
  mixture's standard deviation. New schema `MixtureLiftPrior.json`.
- New diagnostic flag `low_effective_sample_size` on `BayesianResult` and the rows of
  `run_monetary_projection`, for every lift prior. It is set when fewer than 1,000 effective draws
  carry the weight, so the probabilities' standard errors cannot be trusted. With a normal
  `LiftPrior` it means the data lie far outside the prior; with a fitted `MixtureLiftPrior` it is
  rare.
- New names in `foe.bayesian`: `estimate_lift_prior`, `MixtureLiftPrior`, `MIXTURE_SCALES`,
  `MIN_PAST_EXPERIMENTS`.

### Added: ratio metrics per transaction with the delta method

`ContinuousMetricConfig` gains `unit_col`, the column with the randomisation unit's id (the user
id of the experiment export). Per transaction, `run_comparison_suite` then tests the ratio of
totals per variant (total revenue over total orders, i.e. average order value) with the delta
method, which takes the buyer as the unit: a buyer's orders are correlated, and the order-level
tests take them as independent. Without it, with repeat buyers whose spending differs, the
order-level tests rejected in up to 35% of experiments at a nominal 5%; with it, each tail stays
within 1.8–3.0% from 50 buyers a variant (tables in `docs/risk-flags.md`).

- The result's `test_name` is "Delta-method test of ratio of totals". `summary_stats` holds per
  variant the ratio, its standard error, the units with orders and the orders.
- Two variants: a z test of the difference. With `control_label`, `mean_comparisons` (method
  "delta") holds the difference with its interval and Fieller's interval for the relative lift;
  `relative_interval_unbounded` when that interval is the whole line.
- Three or more variants need `control_label`: each is tested against the control with a
  Bonferroni adjustment (`posthoc_results`), and the global p-value is the smallest adjusted one.
- The ratio test replaces both routes per transaction, also with `approach="gamma"`.
- Per visitor, `unit_col` sums each unit's rows first (a missing value counts as 0), and the
  chosen route runs on one row per unit.
- Rows without a unit id, a unit in two variants, or fewer than 2 units with orders in a variant
  are refused with a `ValueError`. `insufficient_variance` when every unit has the same ratio.
- `ContinuousMetricEngine.ratio_test_from_sums` gives the same test from six sums per variant
  (`RatioSums`, new schema `RatioSums.json`), without the rows.
- `analysis_settings` echoes `unit_col`, and the input hash covers the unit ids when it is set.

### Added: hypothesis tests on one sample and on paired samples

A new package, `foe.hypothesis`, tests hypotheses about existing data, outside an experiment. Each
function returns a `SampleTestResult` with the estimate, the interval, the p-value, the statistic,
flags, diagnostics and a one-paragraph conclusion, in JSON and NumPy forms.

- **`test_rate`**: one rate against a stated p₀. By default it uses Laud's corrected score test and
  the interval that inverts it. From 5 expected events each tail is at 0.025 on average (nominal
  0.025). `method="exact"` (Clopper–Pearson) never rejects more than nominal; `method="mid-p"`
  is also available. Fewer than 5 events or non-events raises `sparse_conversions`.
- **`test_mean`**: one mean against a stated μ₀. It uses the generalized lognormal test when the
  log values pass a normality check; zeros count as units without a value (per visitor). Other
  data get the t-test, and `method="t"` asks for it. On lognormal data the t-test rejects "below
  μ₀" in 16% of samples of 10 values (nominal 2.5%). The lognormal route rejects in 2.5–4.1%.
- **`test_paired_rates`**: the difference between two measurements' rates on the same units, by
  Tango's score test and interval (McNemar's test at a difference of 0). The exact conditional
  and mid-p tests of no difference are available with `method=`. It takes the discordant counts,
  the 2 × 2 table or the two 0/1 columns.
- **`test_paired_means`**: the t-test on the differences of two measurements.
- Summaries are accepted where the method allows: events and n, or n, mean and sd.
- On right-skewed data that is not lognormal, no test of a mean holds its level. The new guide,
  `docs/sample-tests.md`, gives the measured error rates.
- New result model `SampleTestResult` with enums `SampleEstimand` and `SampleTestMethod`; new
  schema `SampleTestResult.json`. No new flag codes.

### Added: sample size from the tail of historical data

`PretestEngine.calculate_tail_sample_size` plans the smallest experiment at which each tail of
Welch's test of means stays near its nominal level on a skewed metric (revenue, order value).
When the arms differ in size, the skewness of the metric makes one tail reject too often and the
other too rarely. The size comes from the first-order Edgeworth term of Welch's statistic, with
both arms having the metric's distribution. With equal arms that term is zero, and the planner
returns 0: the power calculation sets the size.

- Pass the skewness (`skewness=`, for example computed over a long history in SQL) or the
  historical values themselves (`history=`, per visitor with the zeros, or per transaction).
- `allocation` gives each challenger's size relative to the control, one ratio for all or one
  per challenger. `tail_tolerance` is the allowed error per tail as a share of its nominal level
  (default 0.2: a 2.5% tail between 2% and 3%).
- Pass a result of `calculate_fixed_sample_size_continuous` as `power_plan` to get the larger of
  the two sizes and which requirement binds.
- The size is first order: in the calibration cells the tail error at the planned size reached
  up to 1.3 times the tolerance.
- A skewness estimated from a history is low for a heavy-tailed metric until the history has
  drawn the tail, so the size is then a lower bound. `growth_ratio` compares the size from the
  whole history with the size from its first tenth.
- `PretestEngine.sample_skewness` and `skewness_growth_ratio` are available on their own.

`calculate_fixed_sample_size_continuous` takes a new `allocation` option (default 1, which
leaves its results unchanged) and returns `n_control`, `n_per_challenger` and `allocation`. With
an unequal split, `n_per_variant` is the control's size and `total_n` adds the challengers' sizes.

### Fixed: least squares keeps its digits on badly scaled covariates

The least-squares fit behind Lin's adjustment (`run_lin_adjustment`) now scales each column of
the design matrix to unit length before solving. Before, a design whose columns differed in size
by many orders lost digits: about 6 correct digits where the inputs allow 13, on a quadratic in a
covariate near 10⁶. A column below 10⁻¹⁵ of the largest could also be dropped without notice, and
its coefficient came back as 0. Typical analyses are unaffected: Lin's adjustment centres its
covariates, and with a covariate near 10⁶ its treatment effect agreed to 11 digits before the
change. Results move only at the level of rounding. A column whose length is at most 10⁻¹⁵ of
the longest is still treated as zero.

## 3.6.0 (2026-12-18)

A minor release: no public field, function or flag code is removed or renamed, and
`schema_version` stays "1". Three things to act on:

- **Upgrade soon if regular-expression filters in `foe.data` can come from people you do not
  trust.** A `REGEX` user filter could close its SQL literal early and add to the query.
- **Seeded Bayesian and lognormal results move once**, within their Monte Carlo error: each arm
  now draws from its own random stream, so reordering or renaming arms no longer changes a seeded
  result. Rerun stored seeded analyses if you compare them with new ones.
- **Some numbers change where they were wrong:** fixed-horizon intervals for the difference with
  very unequal arms, ANOVA and post-hoc tests and Lin's adjustment on values far from zero, and
  degenerate inputs that gave NaN or failed (planners, Welch's test, forecasting, charts).

New: `AnalysisPlan`, an analysis plan written before the data, which `analyze(plan=...)` checks
itself against (`AnalysisResult.plan_check`, six new diagnostic flags, recommendation rule version
"2"). `analyze()`'s `method` now defaults to None, which means `fixed` without a plan.

### Changed: seeded Monte Carlo results no longer depend on the order or names of the arms

The Bayesian engine (`run_probability_analysis`, `simulate_uplift_distributions`,
`run_monetary_projection`, and `analyze(method="bayesian")`) and the lognormal test of means of
the continuous engine drew from one seeded generator, arm after arm. Reordering the challengers,
or renaming arms so that their sorted order changed, handed the draws to other arms, and seeded
results moved within their Monte Carlo error (up to 0.0004 in `prob_beat_control`, 0.0005 in a
lognormal p-value).

Each arm now draws from its own stream, keyed by the seed and the arm's own data (visitors and
conversions; for the lognormal test, its values). An arm draws the same values wherever it
stands and whatever it is called, so equivalent calls give identical results. Two arms with
identical data still draw independently; reordering those two swaps their draws.

**What to expect:** the same seed and the same data still give the same result, call after call.
A seed now gives other draws than in earlier versions, so seeded results move within their Monte
Carlo error once. Stored results reproduced with an old seed will differ by that much.

### Added: an analysis plan, written before the data, that `analyze()` checks itself against

`AnalysisPlan` records the choices of an experiment's analysis before the data arrive: the
primary metric (`primary_metric`), the variants with the control first and their
`expected_split`, the `method` with its `alpha` and `options`, the `sensitivity` methods and,
for `fixed`, `exact` and `bayesian`, the `planned_visitors` of all arms together. `mde`,
`power`, `experiment_id` and `notes` are recorded. An invalid plan raises when it is built.

- **The hash.** `plan.plan_hash()` (or `foe.analysis.plan_hash(plan)`) is the SHA-256 of the
  plan's canonical JSON, with defaults filled in, unset fields and the Bayesian `seed` left out.
  Record it where its date is on record (a ticket, a commit) before the data arrive. FOE cannot
  prove when a plan was written; your record can.
- **`analyze(..., plan=plan)`** takes the method, alpha, options, split and sensitivity methods
  from the plan unless you give them. `plan_hash=` raises if the plan is not the one you
  recorded, and `metric=` names the metric analysed (default: the plan's).
- **`AnalysisResult.plan_check`** lists every difference from the plan (`deviations`, each with
  `field`, `planned`, `used` and its flag) and says whether the call `follows_plan`. The hash is
  also in `analysis_settings.plan_hash`.
- **New diagnostic flags:** `metric_added_post_hoc`, `method_changed`, `alpha_changed`,
  `options_changed`, `arms_changed` and `stopped_before_plan` (fewer visitors than planned, for
  the fixed-horizon methods). More visitors than planned, and changed sensitivity methods, are
  listed without a flag.
- **Recommendation rule version "2".** With `stopped_before_plan`, a fixed or exact primary is
  `continue_collecting_data`: the test is valid only at the planned sample, as with a `look_id`.
  A Bayesian primary keeps its action and lists the flag in `caveats`. Without a plan every
  action is as before.

`analyze()`'s `method` now defaults to None, which means `fixed` without a plan. New public
names: `AnalysisPlan`, `PlanCheck`, `PlanDeviation`, `PlannedCheck` (in `foe.analysis` and
`foe.core.models`) and `foe.analysis.plan_hash`. The options models now live in
`foe.core.models.options`; import them from `foe.analysis` or `foe.core.models` as before.

### Fixed: defined results for degenerate inputs in planners, Welch's test, forecasting and charts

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

### Fixed: precision at large values, an error for values that overflow, and probabilities above 1

Continuous metrics whose values sit far from zero (timestamps, cumulative totals, amounts in
small units) lost digits in some results, and values near 10²⁰⁰ failed inside the result instead
of with a clear error.

- **ANOVA and post-hoc tests** (`ContinuousMetricEngine`): group means are now taken after the
  pooled mean is subtracted. Adding a constant to every value moved F and its p-value by 1.5e-6
  at an offset of 10⁹ and 1.5e-3 at 10¹² (spread 10); now 1.1e-8 and 1.9e-5, the rounding of
  the inputs themselves. Welch's ANOVA, Tukey's HSD, Games-Howell, Welch against control and
  eta squared use the same means.
- **Lin's adjustment** (`run_lin_adjustment`): a continuous outcome is fit around its mean. At an
  outcome offset of 10¹² the p-value moved from 0.0002 to 0.0005; it now moves by about 4e-5.
  Lifts and intervals are unchanged where they were already precise.
- **Overflow:** continuous values whose sum of squares overflows (around 10¹⁵⁴ and above), or
  infinite values, now raise a `ValueError` that asks for a larger unit, in the continuous
  engine and in Lin's adjustment.
- **Bayesian probabilities:** `prob_being_best` (and the monetary projection's
  `prob_best_overall`) could exceed 1 by rounding at very large counts (1.0000000000000013 at
  10¹² visitors); they are now kept within [0, 1].

Results change only where they were wrong in the sixth digit or worse.

### Fixed: confidence intervals of the fixed-horizon test with very unequal arms

The interval for the difference in rates (`ci_diff` of the fixed method, and the
skewness-corrected score interval it comes from) could be wrong when one arm is hundreds of times
larger than the other and a limit lies near −1 or 1, or when one arm has only a few visitors:

- 11 of 861 against 13 of 13 gave a lower limit of −1.0; the limit is −0.99324.
- 0 of 1 against 361 of 187,329 gave a lower limit of −0.0021357; the limit is −0.0021335.
- Swapping the arms, or counting non-conversions instead of conversions, could change a limit
  by up to 0.1 instead of mirroring it.

The limits now match a 60-digit reference to 1e-10 in these cases, and swapping the arms or
counting non-conversions mirrors them to rounding. The p-value and the significance decision
were not affected. Intervals with arms of similar size change by less than 1e-9.

### Fixed: regular-expression filters could end their SQL literal early

The SQL builders of `foe.data` put a `REGEX` user filter (`filter_type=UserFilterType.REGEX`,
`filter_value`) into a raw string literal with only its quotes escaped. In such a literal a
backslash still pairs with the next character, so a value with a backslash before a quote closed
the literal early and the rest of the value became part of the query: `a\') OR TRUE --` turned
the filter into a condition that is always true. Affected: the baseline, binomial, continuous,
event-log and time-series builders, and the shared-scan builders of binomial and continuous
extractions.

The pattern now travels in a regular string literal with every backslash and quote escaped
(`foe.data.sql.ga4.regex_literal`); the literal decodes back to the pattern, so a filter means
what it meant before. Line breaks in any filter value or label are now escaped too: a quoted
literal cannot hold one, and the query failed to parse. `escape_raw_string_literal` is removed.

If filter values in your application can come from people you do not trust, upgrade.

## 3.5.0 (2026-12-18)

A minor release: no field, function or flag code is removed or renamed, and `schema_version` stays
"1". No engine computes a different number, and a call to `analyze()` without the new arguments
returns the same result as in 3.4.0.

- **Recommendations:** `analyze(..., recommend=True)` and `foe.analysis.recommend(result)` turn a
  result into an action (`ship`, `continue_collecting_data`, `do_not_ship`, `stop_and_rollback`
  or `investigate_data_quality`) per challenger and overall. Each one names the evidence it rests
  on and the field it comes from. `AnalysisResult.recommendation`, always `null` before, holds it.
- **Sensitivity checks:** `analyze(..., sensitivity=["bayesian"])` runs other methods on the same
  data next to the method you chose, which stays the primary. When a check reaches a different
  conclusion, the new diagnostic flag `methods_disagree` says so.

`AnalysisResult` has a new field, `sensitivity`, which is empty without checks, and
`analysis_settings` a new optional field, `sensitivity_methods`.

### Added: a machine-readable recommendation from `analyze()`

`analyze(..., recommend=True)` fills `AnalysisResult.recommendation`, and
`foe.analysis.recommend(result)` computes the same from any `AnalysisResult`, also one read back
from JSON. Without either, `recommendation` stays `None`, as before.

A `Recommendation` holds:

- `action`, one of `ship`, `continue_collecting_data`, `do_not_ship`, `stop_and_rollback` and
  `investigate_data_quality` (`RecommendedAction`), and `variants`, the challengers it applies to.
  With several winners, `ship` lists all of them, highest observed rate first. This order is not a
  ranking, because the challengers are not compared with each other.
- `by_variant`: one `VariantRecommendation` per challenger, with its own `action`, `harm_shown`
  (the comparison shows a lower rate than the control's) and `evidence`. Each `Evidence` copies a
  value from the result (`p_value`, `probability_beats_control`, an interval limit, the LLR, the
  z-score or a look's status), says what it was compared with (`threshold`) and names its source
  `field`, for example `comparisons[0].looks[4].llr`.
- `blocking_flags`, `caveats` (the diagnostic flags, which do not change the action),
  `rationale` (text for people) and `rule_version` ("1").

The rules:

- **Any gating flag** (`srm_detected`) gives `investigate_data_quality`.
- **`fixed` and `exact`:** a significant higher rate gives `ship`; anything else gives
  `do_not_ship`. With a `look_id` (repeated looks), every challenger gets
  `continue_collecting_data`, because a fixed-horizon test is valid only once, at the planned
  sample.
- **`bayesian`:** `ship` when P(beat control) is at least 0.95^(1/k) for k challengers, and
  `do_not_ship` at 0.10 or below. With three challengers, a 0.95 cut-off would ship in 13% of
  experiments without a difference; the split level keeps this near 5%.
- **The two sequential methods:** `ship` or `stop_and_rollback` at the first boundary crossing,
  with the direction from the data, and `do_not_ship` at futility or the cap. Only these methods
  say `stop_and_rollback`. Elsewhere harm is `do_not_ship` with `harm_shown`, and whether to roll
  back is your decision.

The overall action is the first of `ship`, `stop_and_rollback`, `continue_collecting_data` and
`do_not_ship` that any challenger has.

The action codes and evidence kinds follow the same stability rules as risk-flag codes;
`rationale` is text and may be reworded in a minor release. The new public names are
`Recommendation`, `RecommendedAction`, `VariantRecommendation`, `Evidence`, `EvidenceKind` (in
`foe.analysis` and `foe.core.models`) and `foe.analysis.recommend`.

### Added: sensitivity checks next to one primary analysis

`analyze(..., sensitivity=["bayesian"])` runs other methods on the same data next to the method
you chose, which stays the primary: its comparisons, `risk_flags` and `recommendation` are the
same with or without checks. Each check is a `SensitivityCheck` in `AnalysisResult.sensitivity`:
its `method`, its `comparisons` as its engine returns them, its own `analysis_settings`, and one
`Verdict` per challenger.

- **Which methods:** `fixed`, `exact` and `bayesian`, each once and not the primary, given as
  names or as options models (`BayesianOptions(seed=1)`). The sequential methods take no checks
  and cannot be one. The exact method keeps its visitor cap (`max_visitors_per_arm`, default
  1,000) and raises above it.
- **Verdicts at one level:** a verdict is `benefit`, `harm`, `none` or `untestable`
  (`insufficient_variance`), judged at the primary's one-sided error per comparison: alpha per
  comparison / 2 for a two-sided fixed or exact primary, 1 − 0.95^(1/k) for the Bayesian one.
  At their own levels the methods differ often by design (a two-sided 5% test against a 95%
  probability rule); at one level they differ in about 0.1–5% of experiments. Each verdict shows
  the primary's verdict next to it and its evidence, with the path of the field it comes from.
- **`methods_disagree`**, a new diagnostic flag, is added to `risk_flags` when a verdict differs
  from the primary's. The conclusion then depends on the method. Report the primary and say so;
  do not switch to the method that agrees with you. It does not change the recommendation, which
  lists it under `caveats`.
- A check's own flags stay on its comparisons. The SRM check still runs once on every call and
  gates the checks as well.

New optional field `analysis_settings.sensitivity_methods`. New public names: `SensitivityCheck`,
`Verdict`, `VerdictKind` (in `foe.analysis` and `foe.core.models`).

## 3.4.0 (2026-12-16)

A minor release: no field, function or flag code is removed or renamed, and `schema_version` stays
"1". No engine computes a different number.

- **`analyze()`** (`from foe import analyze`) is a new single entry point for a conversion
  experiment. It runs the sample ratio mismatch check and then one method (`fixed`, `exact`,
  `bayesian`, `sequential` or `group_sequential`). It returns one `AnalysisResult` with every
  challenger's comparison, the risk flags of all parts and the settings used. The engines are
  unchanged, and calling them directly works as before.
- **Conclusion texts** in every engine now state what the result shows, quote the numbers and name
  no action. "Strong Winner" becomes "Likely better (P ≥ 95%)", and "Asymmetric Bet" is gone. If
  you match on `conclusion` text, switch to the fields (`is_significant`, `prob_beat_control`,
  `risk_flags`). Displaying the text needs no change.
- **Fixed:** three monetary conclusion texts contradicted their numbers. The worst was the
  frequentist one-sided loss, which said "cost at most" where the bound is a minimum. If you
  reported one of those, read it again.

Every result's `analysis_settings` has a new optional field, `srm_alpha`, which is `null` outside
`analyze()`.

### Changed: conclusion texts state what the result shows, in every engine

Every `conclusion` was checked against the fields of its result, and reworded where it said more
than they do. Each text now states the test's result and quotes the numbers. It names no action
("roll out", "discard", "safe", "do not deploy"), and it never reads a non-significant result as
"no effect". If you match on the text, switch to the fields (`is_significant`, `prob_beat_control`,
`risk_flags`), as [stability](docs/stability.md) advises.

What changes:

- **Bayesian** (`run_probability_analysis`, `run_monetary_projection`): "Strong Winner" becomes
  "Likely better (P ≥ 95%)", "Clear Loser" becomes "Likely worse (P ≤ 10%)", and "Asymmetric Bet"
  is gone: those results are "Inconclusive". The thresholds are unchanged. Every text says the
  probability holds "under the priors used", and with several challengers that the probabilities
  are not corrected for multiplicity. The monetary texts quote the expected gain and the expected
  loss. A probability prints as "> 99.9%" or "< 0.1%", never "100.0%" or "0.0%".
- **Fixed-horizon z-test and Boschloo**: "Significant positive / negative difference" (was
  "Significant Positive / Negative Impact … clear winner … You can confidently roll this out") and
  "Inconclusive" (was "Inconclusive / Flat"). Both quote the interval for the difference, or its
  bound for a one-sided test. With a false-positive risk, the text quotes it without a verdict.
  `generate_conclusion_statement` and `BoschlooEngine.generate_conclusion_statement` take optional
  `ci_diff` and `alpha`.
- **Non-inferiority**: "Non-inferiority shown / not shown", quoting the one-sided lower bound and
  the margin.
- **mSPRT**: "Significant gain" and "Significant loss" (were "Winner Declared" and "Significant
  Loss"); the test "can stop here with its error rate kept". The trajectory's status values are
  unchanged.
- **Continuous metrics**: "Significant difference in mean …" (was "Significant Variance Detected")
  and "Inconclusive" (was "No Significant Difference … performs similarly across all groups").
- **Behavioural (Welch)**: "Significant positive / negative difference" and "Inconclusive"; a
  non-significant lift is no longer called "likely due to random chance".
- **Interaction**: the terms are on the log-odds scale of the logistic model, and the texts say so
  and quote the coefficient and p-value (q-value on the pairwise screen; new `p_label` argument).
  The labels are "Significant positive / negative effect", "Inconclusive", "No significant
  interaction", and "Positive / Negative interaction". They were "… Independent Effect", "Flat",
  "Independent … safe to run them concurrently", and "Synergy Detected" / "Clash/Cannibalization"
  with deployment advice.
- **SRM**: a pass reads "No sample ratio mismatch detected" (was "PASS … It is safe to proceed").
  A mismatch says to wait "until the cause of the mismatch is found" (was "the tracking or routing
  bug").
- **Pretest and forecasts**: the power text no longer advises; forecast texts say that their totals
  are sums of the per-period forecasts, whose intervals are per period.
- p-values print as "p = 0.0123" or "p < 0.0001".

#### How the reported probabilities hold up

`prob_beat_control` and `prob_being_best` are calibrated under the priors used. When your
experiments' true effects are much smaller than the lift prior allows, they are overconfident.
With true lifts of about ±2% and 5,000 visitors an arm, reports of 95% or more are right in only
about 66% of experiments under the default prior. The risk-flags page has the table.

### Added: `analyze()`: the SRM check and one method in one result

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

### Fixed: three monetary conclusion texts that contradicted their numbers

- `generate_monetary_conclusion` (frequentist), one-sided test of a loss
  (`AlternativeHypothesis.LESS`): the text said the variant would "cost at most" the interval's
  bound. The interval is (−∞, bound), so the loss is **at least** that bound; the point estimate is
  a larger loss. It now says "at least".
- The same function now applies its zero check to every alternative: a significant result whose
  own range includes zero is called directional, as in the continuous engine. Before, a
  significant result was described as a gain or loss even when its own range included zero. And a
  non-significant result no longer claims its range "includes no impact at all, or a loss"
  whatever the range was.
- The continuous engine's monetary text wrote a loss with a minus sign ("a loss of -5,000"); it
  now writes "a loss of 5,000".

Reread any one-sided loss projection you reported from the frequentist text.

## 3.3.0 (2026-12-16)

A release of fixes that change results in three engines, each found by the calibration suite.
In all three, the smaller of two unequal arms was treated unfairly.

- **`BayesianEngine`** called the smaller arm a "Strong Winner" too often when nothing had
  changed: up to 8.4% of experiments at a nominal 5%. With an informed prior and a rate that had
  drifted since the history, it reached 10% to 80%. The engine now uses a default N(0, 1) prior on
  the log lift. It takes history as an argument, `history=History(...)`, and splits it between the
  arms so that a drift favours neither arm. Both stay at or below 5.25%. Results also report the
  Monte Carlo standard error of `prob_beat_control` and `prob_being_best`.
- **`BoschlooEngine`'s intervals** are now exact unconditional score intervals. Before, a
  one-sided bound could miss the truth in 9.9% of experiments at a nominal 5%.
- **`run_lin_adjustment`** rejected up to 19.6% at a nominal 5% on conversions with unequal arms.
  Binary outcomes now get a skewness-corrected score test, at most 5.3% on the calibration grid.
  Every outcome's standard error now includes the variance of the covariate mean.

Re-run Bayesian analyses with unequal arms or an informed prior. Also re-run small-sample Boschloo
intervals and covariate-adjusted analyses of conversions with unequal arms (see "Fixed" below).

Two functions are deprecated and will be removed in 4.0: `get_informed_beta_prior`, replaced by
`history=`, and `mc_margin(p, ess)`, replaced by `mc_margin(se=...)`.

The description of `reduction_factor` no longer suggests passing a CUPED variance ratio. Doing so
made `run_synthesis` reject 9–16% at a nominal 5%. Use `reduction_factor=1.0` or
`run_lin_adjustment` instead.

Not fixed in this release: on heavy-tailed revenue with unequal arms, Lin's adjustment still
reaches up to 7.7% at a nominal 5%. `docs/risk-flags.md` lists the measured rates.

### Deprecated: `get_informed_beta_prior` and `mc_margin(p, ess)`

`get_informed_beta_prior` warns that it is deprecated: its prior, given as `beta_prior`, is shared
by the arms and favours one of them when the rate has drifted from the history. Pass
`history=History(conversions, visitors, weight)` to the engine instead. `mc_margin(p, ess)` warns
too: pass `mc_margin(se=result.prob_beat_control_mc_se)`. Both will be removed in the next major
version.

### Fixed: known error rates of the Bayesian decision rules

The calibration suite now measures how often `BayesianEngine` calls a challenger a "Strong Winner"
(`prob_beat_control` at least 0.95) when the arms do not differ. With the flat prior and arms of
equal size it did so in at most 5% of experiments. With unequal arms the smaller arm won too
often, because the Beta prior shared by the arms pulls it further towards the prior's mean: at a 1%
base rate 8.4% with 50 and 200 visitors and 6.0% with 1,250 and 5,000. An informed prior from
`get_informed_beta_prior` did the same when the rate had moved since the history (10% after a
drift of a tenth, 80% after a third). These two are fixed in this release (see "the Bayesian engine
ties the arms together"). With three challengers at least one is called a "Strong Winner" in about
11% of such experiments, as there is no multiplicity correction.

The risk-flags page lists the rates, and the docstrings of `BayesianEngine` and `mc_margin`
summarise them.

### Fixed: the Bayesian engine ties the arms together and reports its Monte Carlo error

`BayesianEngine` gave every arm the same Beta prior and no prior on the lift, so with arms of
unequal size the smaller arm was called a "Strong Winner" too often when nothing changed (up to
8.4% at a nominal 5%), and an informed prior made it worse once the rate had drifted from the
history (10% to 80%). Three changes:

- **Default lift prior.** Without `lift_prior` the engine now uses N(0, 1) on the log lift
  (`DEFAULT_LIFT_PRIOR`, the same as `get_lift_prior(0, "wide")`), in `run_probability_analysis`,
  `run_monetary_projection` and `simulate_uplift_distributions`. "Strong Winner" now appears in at
  most 5.25% of experiments with no difference, for any split of visitors on the calibration grid.
  `prob_beat_control` and the other numbers change a little for every call without a lift prior,
  most with few conversions; at 20,000 visitors an arm the power to detect a 10% lift is unchanged
  (72.4% against 72.5%). `analysis_settings.lift_prior` records the prior used.
- **History as an argument.** `history=History(conversions, visitors, weight)` splits the history's
  pseudo-observations between the arms in proportion to their visitors, so every arm moves the same
  fraction towards the historical rate and a drift favours neither arm ("Strong Winner" at most
  5.0% on the grid). The result's `prior_alphas` and `prior_betas` give each arm's prior, and
  `analysis_settings.history` echoes the history.
- **Monte Carlo standard error.** `BayesianResult` has `prob_beat_control_mc_se` and
  `prob_being_best_mc_se` (the monetary rows `prob_beat_control_mc_se` and
  `prob_best_overall_mc_se`), from the variance of a self-normalised importance-sampling estimate.
  `mc_margin(se=result.prob_beat_control_mc_se)` covers the exact probability in 94–96% of runs at
  a nominal 95%; the Kish effective sample size behind `mc_margin(p, ess)` covered as little as 77%
  under a lift prior the data contradict.

If you passed `beta_prior=BetaPrior(*get_informed_beta_prior(...))`, pass
`history=History(conversions, visitors, weight)` instead.

### Fixed: intervals of Boschloo's engine no longer miss too often on one side at small counts

`BoschlooEngine` reported Newcombe's hybrid score interval for `ci_diff` and a MOVER interval with
Wilson limits for `ci_relative`. At the small counts this engine is meant for, their two tails were
unequal and favoured the smaller arm: a one-sided bound missed the true difference in up to 9.9% of
experiments at a nominal 5% (20 control and 5 challenger visitors), and two-sided tails up to 4.1%
at a nominal 2.5%.

Both intervals are now exact unconditional score intervals (the tail method of Chan & Zhang 1999,
as given by Agresti & Min 2001). Each tail misses the truth at most α/2 (α for a one-sided bound)
at every pair of rates, with one small exception: the limit search can skip an accepted stretch of
parameter values narrower than its scan step, and in the designs measured a tail then missed at
most 2.52% at a nominal 2.5%. `ci_method` and `ci_relative_method` are now
`"exact_unconditional_score"`.

What changes for callers:

- **Intervals are wider**, by 1–18% at these sizes (most with a small arm), and their limits move.
  `p_value` and `is_significant` (Boschloo's test) are unchanged. The interval inverts the exact
  score test, not Boschloo's test, so in borderline cases they can still disagree.
- **`ci_relative` is always defined**: its lower limit is −100% when the challenger has no
  conversions, and its upper limit is +∞ when the control has none. `relative_interval_undefined`
  no longer comes from this engine.
- **Slower**: the intervals add about 4 s a challenger at 100 : 400 visitors and about 20 s at
  1,000 : 1,000 (the engine's cap), where Boschloo's test itself takes about 19 s.

### Fixed: Lin's adjustment keeps its error rate with arms of unequal size and covers the population effect

`run_lin_adjustment` tested every outcome with an HC3 standard error and a normal reference. With
arms of unequal size that statistic is skewed on conversions: it rejected too often in the
direction "the smaller arm is lower", up to 19.6% at a nominal 5% with 0.5 expected conversions in
the smaller arm and 7.6% with 12.5, and its intervals missed on the same side. And when a variant
changed how the outcome depends on the covariate, `ci` missed the effect in the population in
3.2–4.1% of experiments per tail at a nominal 2.5%, however large the sample.

What changes for callers:

- **Binary outcomes** (every value 0 or 1) are now tested with a skewness-corrected score built
  from the regression: the binomial variance and skewness at the regression fitted under the
  null. `ci` and `ci_relative` are the values that test does not reject, and
  `ci_relative_method` is now `"scas"`. On the calibration grid the false-positive rate is at most
  5.3% at a nominal 5%, and each interval tail misses at most 3.1% at a nominal 2.5% (with about
  3 expected conversions in the smaller arm).
- **Every outcome**: `std_err`, the test and the intervals include the variance of the covariate
  mean, (b_challenger − b_control)² Σ(x − x̄)² / N². `ci` now covers the effect in the population
  when the slopes differ (2.3–2.7% per tail). When a variant scales the outcome without changing
  its dependence on the covariate, the term is small: on lognormal data with a 30% lift
  `std_err` grows by about 0.4% in the median data set, and by 2–5% in one data set in twenty.
- **`ci_relative` on binary outcomes** is now defined when the challenger has no conversions (its
  lower limit is −100%). Its lower limit is never below −100%; its upper limit is +∞ when the
  control mean is too imprecise to bound the ratio.
- **Slower on binary outcomes**: with 1,000,000 rows and three challengers, about 1.6 s instead of
  1.0 s with a whole-number covariate (such as pre-period sessions) and about 4.3 s instead of
  1.1 s with a continuous one.

Heavy-tailed continuous outcomes are unchanged: with unequal arms the test of means still exceeds
its level (up to 7.7% at a nominal 5% on lognormal data with shape 1.5). Re-run covariate-adjusted
analyses of conversions with arms of unequal size.

### Fixed: no CUPED variance ratio as a reduction factor; known error rates of Lin's adjustment

The description of `ExperimentInput.reduction_factor` and the docstring of `run_synthesis` offered a
CUPED variance ratio as a value for φ. That use is wrong: `run_synthesis` tests the unadjusted
conversion counts, whose variance CUPED does not change, so a factor below 1 makes the test reject
too often. At a nominal 5% the false-positive rate is 9% at a pre-period correlation of 0.5 and 16%
at 0.7. The text now says that a φ below 1 is valid only when the variance of the tested difference
really is smaller, and `apply_cuped`'s docstring says the same. Nothing in the code changes.

If you passed a CUPED variance ratio as `reduction_factor`, rerun those analyses with
`reduction_factor=1.0`, or analyse the user-level data with `run_lin_adjustment`, which adjusts for
the pre-period covariate and tests the adjusted effect.

#### Lin's adjustment with arms of unequal size

The calibration suite now measures `run_lin_adjustment`. With arms of equal size it keeps its error
rate. With unequal arms its statistic is skewed: on conversions it rejects too often in the
direction "the smaller arm is lower" (at a nominal 5%: 19.6% with 0.5 expected conversions in the
smaller arm, 12.3% with 2.5, 7.6% with 12.5), and on heavy-tailed revenue up to 8.4%. When a variant
changes how the outcome depends on the covariate, `ci` also undercovers the effect in the
population. The docstring and the risk-flags page list the rates; a fix is planned. Until then,
plan arms of equal size for a covariate-adjusted analysis of conversions.

## 3.2.0 (2026-12-15)

A release that changes results of the continuous-metric engine (`run_comparison_suite`). Its
tests of means overstated significance when the variants' spreads differed: the Gamma route (per
transaction, and per visitor as the two-part hurdle) and the count route pooled one dispersion
over all variants, and called a smaller variant with a heavier tail significant up to 31% of the
time at a nominal 5% (per visitor 21%, at every sample size); count KPIs reached 16%. Each variant
now gets its own dispersion, and counts are tested with Welch's ANOVA. On the heuristic route,
skewed data that look lognormal get a new lognormal test of means, which brings that route from
up to 41% to at most 7.1% on lognormal data, with intervals for the difference and the ratio of
the means. Re-run continuous analyses whose conclusion matters, especially with unequal variant
sizes (see "Fixed" below). Heavy-tailed data that are not lognormal still reject too often at
small samples; no test that uses the sample alone avoids that, and `docs/risk-flags.md` lists the
measured rates.

Field names, flag codes and `schema_version` ("1") are as in 3.1.0, but some values change: if you
match on them, update the match.

- `test_name`: "Gamma GLM (Welch test of means)" and "Two-Part Hurdle (Welch test of means)" (were
  "… (Wald test of means)"); "Welch test on counts" (was "Negative Binomial Regression (LRT)");
  new on the heuristic route: "Lognormal test of means".
- `test_statistic_name`: "F" on the Gamma and count routes (were "Wald" and "LR"); "D2" on the
  lognormal route.
- Post-hocs against the control: Welch t pairs (`statistic_name` "t", were "z" and "LR"), and
  "log_ratio" on the lognormal route, which has no Games-Howell table; `posthoc_test_name`, and on
  the Gamma route the two-part `spend_test_name` / `spend_test_statistic_name`, change to match.
- One variant with all-equal values (for example a broken variant at zero) no longer sends the
  test to the rank-test fallback: Welch's test compares the other variants against that constant
  mean.

New and optional: `ContinuousMetricResult.mean_comparisons` (`MeanComparison`) and the
`mean_comparisons` option of `run_business_case`, whose rows now also carry `interval_method`.

### Added: a lognormal test of means for skewed revenue data

On the heuristic route of `ContinuousMetricEngine.run_comparison_suite`, non-normal data used to
get Welch's ANOVA. On heavy-tailed data with arms of different sizes or shapes that test rejects
far too often: on lognormal values with equal means at a nominal 5%, up to 29% per visitor and up
to 41% per transaction with 12-row arms, as the small arm's tail is mostly not in the sample.

Now, when the log values of every variant's positive values pass D'Agostino's normality test (at
least 8 positive values per variant; each variant at the Šidák level 1 − 0.95^(1/G), so that on
lognormal data the check rejects 5% of the time whatever the number of variants), the engine
tests the means with the generalized variable of Krishnamoorthy and Mathew (2003) for lognormal
means, per visitor with the share of visitors who buy: `test_name` "Lognormal test of means", `test_statistic_name` `"D2"`. It uses 100,000 draws
with a fixed seed, so the same data give the same answer. Two variants get the equal-tailed
generalized p-value; with more, an overall test from the same draws. On lognormal data the route
now rejects at most 7.1% (was 41%) and 5.9% per visitor (was 29%); the rest comes from data sets
whose check rejects lognormality, which still go to Welch's ANOVA.

- New optional field `mean_comparisons` on `ContinuousMetricResult` (a list of `MeanComparison`):
  for each challenger against the control (needs `control_label`), the means, their difference
  and ratio, with intervals at 1 − alpha from the same draws. Post-hocs against the control
  (`statistic_name` `"log_ratio"`, Bonferroni) replace Games-Howell on this route.
- New option `mean_comparisons` on `run_business_case`: pass the result's `mean_comparisons` to
  project from the test's own interval (per visitor, two-sided); each row reports
  `interval_method` (`"lognormal"` or `"delta"`).

Data that are heavy-tailed and not lognormal still go to Welch's ANOVA and keep its error; the
method page lists the measured rates.

### Fixed: continuous tests of means no longer overstate significance when the arms' spreads differ

The Gamma route of `ContinuousMetricEngine.run_comparison_suite` (per transaction, and per visitor
as the two-part hurdle) and the count route (negative binomial) tested equal means with one
dispersion shared by all arms. When the arms' spreads differ, that misstates the variance of the
arm that differs: on lognormal data with equal means, a challenger with a heavier tail than the
control was called significant 31% of the time at a nominal 5% (200 and 50 orders), and per visitor
21% at every sample size measured, from 10,000 to 160,000 visitors; the other way round almost
never (0.5%–1.4%). On counts with unequal dispersions the rate reached 16%.

What changes:

- **Gamma route:** each arm gets its own (Pearson) dispersion, and the means are compared on the
  log scale with Welch's test: `test_statistic_name` is `"F"` (was `"Wald"`), and the post-hocs
  against the control are Welch t pairs (`statistic_name` `"t"`). The two-part breakdown's spend
  test on this route is the same test.
- **Count route:** the test of means is Welch's ANOVA on the counts (Welch t pairs against the
  control), reported as "Welch test on counts" with `test_statistic_name` `"F"` (was `"LR"`). The
  negative binomial fit still reports `dispersion_alpha`.
- A variant whose counts (or values) are all equal, for example a broken variant with zero counts,
  no longer makes Welch's test fail: the test compares the other variants against that constant
  mean.
- **Re-run analyses on these routes whose conclusion matters**, in particular where the arms
  differ in size or spread: `p_value`, `is_significant` and the post-hocs have new values.

The error that did not shrink is gone. Per visitor, with the heavier tail in a challenger with a
quarter of the control's visitors, the rate is now 12.7% at 2,000 control visitors, falling to
7.3% at 40,000 and 5.9% at 160,000, and no design falls far below 5%. On counts the rate is at
most 7.4%. Heavy tails still make every test of means reject too often when the arms are small and
differ in size or shape, and on the Gamma route also when small arms are alike (with 12-row arms
up to 31%, and 22% with equal tails): no test that uses the sample alone avoids that. The
measured rates are listed under "What no flag can catch" in the risk-flags page.

## 3.1.0 (2026-12-15)

A release of fixes that change results: two tests of conversion rates overstated significance
when the arms had uneven traffic. The fixed-horizon z-test (`FrequentistEngine.run_synthesis`)
reached 7.4% false positives at a nominal 5% in a one-sided test against a challenger with a
quarter of the control's traffic, and up to 10% two-sided at small counts. The group-sequential
test (`GSDEngine`) reached up to 12% in one-sided tests with uneven splits, and up to 11% in
one-sample tests. Both now use the skewness-corrected score test, and `run_synthesis` reports the
confidence intervals that match it. If you run either test with uneven traffic, or one-sample
group-sequential tests, re-run any analysis whose conclusion matters (see "Fixed" below). With
equal arms results barely move. The mSPRT's futility conclusion is reworded: it no longer rules
out effects smaller than the MDE. Field names, flag codes and `schema_version` ("1") are as in
3.0.0. `ci_relative_method` has a new value, `"scas"`, and `ci_relative` from `run_synthesis` is
now also reported when the challenger has no conversions.

### Fixed: the fixed-horizon z-test no longer overstates significance with unequal arms

`FrequentistEngine.run_synthesis` compared conversion rates with a Wald z-test on the unpooled
standard error. With unequal arms that statistic is skewed: the direction against the arm with
less traffic was called significant too often. At a nominal 5%, with a challenger getting a
quarter of the control's traffic, a one-sided "less" test came out significant 7.4% of the time
when the rates were equal and the smaller arm expected 12.5 conversions, and 6.1% with 50
expected conversions; two-sided up to 10%. `ci_diff` and `ci_relative` missed the true value on
the same side.

The test is now the skewness-corrected score test (Laud 2017), the statistic group-sequential
tests switched to in this release, and `ci_diff` and `ci_relative` are the intervals that invert
it (Laud 2017, Appendix A.1 and A.2). Both directions now keep the significance level with unequal
arms, and the intervals still exclude zero exactly when `is_significant` is true.

What changes in the output:

- **Re-run fixed-horizon analyses with uneven traffic splits.** `p_value`, `is_significant`,
  `ci_diff` and `ci_relative` have new values; with equal arms the changes are small, with
  unequal arms and few conversions they can change the decision.
- `ci_relative_method` is `"scas"` for `run_synthesis` (it was `"fieller"`, or
  `"mover_wilson_log"` when both arms were at 0% or 100%). `run_lin_adjustment` still reports
  `"fieller"`.
- `ci_relative` is now reported when the challenger has no conversions (lower limit −100%), and
  it is bounded whenever the control has a conversion, so `run_synthesis` no longer raises
  `relative_interval_undefined` or `relative_interval_unbounded`.
- `standard_error` is unchanged: the unpooled standard error of the difference, now described as
  a description of the estimate; the test does not divide by it.
- With both arms at 0% or 100% the test and intervals no longer switch method; `warning` is
  reworded and `insufficient_variance` is still raised.

With about two expected conversions in the smaller arm the rate can still sit slightly above the
level (up to 5.8% at 5%); such results carry `sparse_conversions`, and `BoschlooEngine` is exact.
Sample-size and power planning still size for the Wald approximation of the test.

### Fixed: group-sequential tests no longer overstate significance with unequal arms or in one-sample tests

`GSDEngine.process_test_trajectory` compared the boundaries with a z-score whose distribution is
skewed for conversion rates far from 50% at small counts. Two cases overstated significance: a
one-sided test in favour of a challenger with less traffic than the control (up to 12% false
positives at a nominal 5% with a 1:4 split and three challengers, 9% with one challenger), and a
one-sample test against `baseline_cr` (up to 11%). In both, the opposite direction was too strict.

The test statistic is now the skewness-corrected score (Laud 2017, following Gart & Nam 1990),
reported in `z_score`. One-sided tests with uneven traffic splits now keep their false-positive
rate at the nominal level, and one-sample tests hit it on average. The boundaries are unchanged.

What changes for callers:

- **Re-run one-sided group-sequential analyses with uneven traffic splits, and one-sample
  analyses.** Their `z_score` and `status` can change.
- With equal arms the correction is zero. `z_score` then differs only by the factor
  √((N − 1)/N), with N the visitors of both arms: 0.05% at 1,000 visitors.
- Trajectories now carry `sparse_conversions` in `risk_flags` when, at the last look, an arm has
  fewer than 5 conversions or 5 non-conversions.
- One limit remains for one-sample tests with few expected conversions. Counts are whole
  numbers, so the false-positive rate swings around the nominal level as the sample size changes,
  in both directions. With four looks at a nominal 5%, the highest rate over the sample sizes
  checked is 6.6% when 10 to 40 conversions are expected over the whole test, 6.0% for 40 to 100,
  5.5% for 100 to 300 and 5.3% for 300 to 1,000.

### Fixed: mSPRT futility conclusion no longer rules out smaller effects

`SequentialEngine.generate_sequential_conclusion` said a variant that crossed the lower
(futility) boundary was "highly unlikely to result in a positive impact". The boundary does not
support that: it means the data favour no difference over a difference of the size the test was
set up to detect (the MDE). In simulation, with a true gain of a quarter of the MDE, up to 40% of
tests stop at this boundary first. The text now says that a smaller effect is not ruled out.

The status code `loser` and the boundary itself are unchanged. Callers that match on the old
sentence should match on the `Futility Reached` prefix or on the status instead.

The mSPRT's false-positive rate is now checked on every build: across 180 settings (base rates
1–20%, 20 to 2,000 visitors a day, 14 and 56 daily looks, uneven splits, three challengers,
one-sample tests) it stays at or below 2.3% at a nominal 5%.

## 3.0.0 (2026-12-13)

A major release that changes how results come back. Every engine now returns a model with a JSON
schema: the Lin adjustment, SRM and interaction results were dicts, and the sequential and
group-sequential trajectories were DataFrames. Python code that indexes those results or reads
the trajectory columns needs small edits; "Migrating from 2.x to 3.0" in `docs/stability.md` maps
every change. No numbers change, and JSON written by 2.x still validates: the row results keep
their keys, and `schema_version` stays "1". FOE now needs Python 3.11 or later and numpy 2.3.1,
scipy 1.15.3 and pandas 2.3.0 or later. On Python 3.10, or with older pins, stay on v2.4.0.

### Breaking: every result is a model: row results and trajectories

The five results that were plain dicts, and the two that were DataFrames, are now Pydantic models
with JSON schemas, like every other FOE result. See "Migrating from 2.x to 3.0" in
`docs/stability.md` for the full mapping.

#### Row results

`run_lin_adjustment`, `SRMEngine.calculate_chi_squared`, `SRMEngine.diagnose_segments`,
`run_interaction_analysis` and `screen_pairwise_interactions` return `LinAdjustmentRow`,
`SrmCheck`, `SrmSegmentRow`, `InteractionTerm` and `InteractionScreenTerm` models. The field names
are the old keys, and the JSON is unchanged. Read `row.p_value` instead of `row["p_value"]`, and
serialize with `foe.schemas.to_json` instead of `json.dumps`. `analysis_settings` is an
`AnalysisSettings` model, and `risk_flags` holds `RiskFlag` values, which compare equal to their
codes.

#### Trajectories

`SequentialEngine.process_test_trajectory` and `GSDEngine.process_test_trajectory` return one
`SequentialTrajectory` or `GroupSequentialTrajectory` per challenger, with one look per date,
instead of one DataFrame for all challengers. `to_frame()` and `to_arrays()` give a challenger's
looks as a DataFrame or as NumPy arrays, and `final` gives the last look. Renamed fields:

| 2.x column | 3.0 field |
|---|---|
| `visitors_var`, `conversions_var` | `visitors`, `conversions` |
| `visitors_ctrl`, `conversions_ctrl` | `control_visitors`, `control_conversions` |
| `info_fraction_t` | `information_fraction` |
| `marginal_z_bound` | `z_bound` |
| `max_visitors` (on every row) | `analysis_settings.max_visitors` |

Both trajectories now carry `analysis_settings`: alpha before and after correction (Bonferroni for
the sequential test, Šidák for the group-sequential test), τ, the type II error, the visitor cap,
the spending function, the one-sample baseline, `input_hash`, and a `look_id` you can pass in. Input
that used to give an empty DataFrame (no rows, no challenger, no control rows, `max_visitors <= 0`)
raises `ValueError`. `VizEngine.get_sequential_chart_data` takes the list of trajectories, and
`get_interaction_forest_plot` the list of `InteractionTerm` models. `GSDSpendingMethod` moved to
`foe.core.models`; `foe.sequential` still exports it.

### Breaking: Python 3.10 no longer supported

FOE now requires Python 3.11 or later (`requires-python = ">=3.11"`). Python 3.10 reached end of
life in October 2026, and current releases of numpy, scipy and pandas no longer support it. On
Python 3.10, keep the v2.4.0 pin. CI tests Python 3.11 to 3.14.
`docs/stability.md` now says when a Python version is dropped: only in a major release, after its
end of life, and announced in the release before.

### Breaking: numpy 2.3.1, scipy 1.15.3 and pandas 2.3.0 are the minimum versions

FOE now requires numpy >= 2.3.1, scipy >= 1.15.3 and pandas >= 2.3.0 (before: numpy >= 1.21,
scipy >= 1.7, pandas >= 1.3). The old floors were never tested, and versions that old no longer
install on the Python versions FOE supports. CI now runs the full test suite on exactly these
minimum versions as well as on the newest ones, so the declared floors are tested floors. If
your environment pins older versions, upgrade them before upgrading FOE.

## 2.4.0 (2026-12-13)

A fix that changes results: the group-sequential test (`GSDEngine`) overstated significance,
with up to 14.9% false positives at a nominal 5%. If you use it, re-run any analysis whose
conclusion matters (see "Fixed" below). Also new: one-sided group-sequential tests. Nothing else
changes; field names, flag codes and `schema_version` ("1") are as in 2.3.0. FOE is now also
tested on Python 3.14. **Advance notice:** 3.0.0 drops Python 3.10, which reached end of life in
October 2026.

### Added: one-sided group-sequential tests

`GSDEngine.process_test_trajectory` takes `alternative` (`two-sided`, the default, `greater` or
`less`), for the common question "is the variant better?". A one-sided test spends the
one-sided function at alpha and rejects when z ≥ `marginal_z_bound` (`greater`) or
z ≤ −`marginal_z_bound` (`less`). `GSDEngine.lan_demets_alpha_spent` takes the same argument.

### Fixed: group-sequential boundaries

`GSDEngine.process_test_trajectory` overstated significance. Each look was tested at the
cumulative alpha spent so far, which counts the early alpha again at every later look. At a
nominal 5% the false-positive rate was 5.9% (O'Brien–Fleming-type) and 9.0% (Pocock-type) with
four looks, and 7.9% and 14.9% with 28 daily looks. Each look's boundary now spends only the
alpha added since the previous look, given that no earlier look crossed, so the rate is 5% however
many looks there are.

**What changes for the same call:**

- `marginal_z_bound` is the corrected boundary. It is unchanged at the first look; later looks
  need a larger |z|.
- The two-sided O'Brien–Fleming-type spending is now the published two-sided form: the one-sided
  function at alpha / 2 on each side. It spends less early (0.0031 instead of 0.0056 by half the
  information) and changes the first look's boundary too. Pocock-type spending is unchanged.
- With more than one challenger, each is tested at the Šidák level 1 − (1 − alpha)^(1/m), as in
  the fixed-horizon engine. Before, each was tested at the full alpha (12.4% family-wise
  false positives with three challengers).
- `status` is final: once a look is `significant`, later rows stay `significant`. The first row
  that reaches `max_visitors` is the final look; later rows repeat it.
- A row whose information grew by less than 0.1% since the last look is not a new look and
  repeats the last look's values. Cumulative counts that decrease now raise `ValueError`.

Re-run any group-sequential analysis whose conclusion matters: a `significant` from an earlier
release may not hold.

## 2.3.0 (2026-12-13)

Additive: every experiment result now says how it was computed and from which data
(`analysis_settings`, with `input_hash`, `look_id` and the FOE version). Two things to check when
upgrading: seeded Bayesian numbers change once (first entry), and the dict results gain an
`analysis_settings` key, so code that requires an exact set of keys needs it added. Field names,
flag codes and `schema_version` ("1") are unchanged.

### Changed: seeded Bayesian draws

`run_probability_analysis` now draws from a generator of its own for each call, seeded with the
call's `seed`. Without a `seed`, it first draws one from the engine's generator. An engine created
with a seed is still deterministic over a sequence of calls, but its numbers differ from earlier
releases: re-pin any exact Bayesian values you compare against a fixed seed. Before, a seed
reproduced only the first call on an engine.

### Added: settings echo and input hash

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

## 2.2.0 (2026-12-12)

Additive for Python callers: relative-lift intervals, structured risk flags, published JSON
schemas with a `schema_version`, and JSON that round-trips. One change for JSON readers:
infinite values are now written as `"Infinity"` / `"-Infinity"` instead of `null` (see the first
entry). Requires `pydantic>=2.8`. What later releases may change is in `docs/stability.md`.

### Changed: JSON encoding of infinite and NaN values

Infinite and NaN values are now written to JSON as the strings `"Infinity"`, `"-Infinity"` and
`"NaN"`, instead of `null`. Before, an infinite bound (one side of a one-sided `ci_diff`, or an
unbounded `ci_relative`) became `null`, and that JSON could not be validated back into the
model. Now every model round-trips: `model_validate_json(model_dump_json())` gives an equal
model.

**JSON readers:** a reader of one-sided `ci_diff` or unbounded `ci_relative` sees a string where
it saw `null`. `null` now always means "not computed or not applicable". Python callers see no
change. See `docs/stability.md`.

### Added: schemas and versioning

- **`foe.schemas`**: `all_schemas()` and `schema(name)` give the JSON schema of every public
  model, of `BetaPrior` and `LiftPrior`, and of the five dict results; `to_json(value)` and
  `from_json(name, text)` serialize and validate with the encoding above. Use `to_json` for dict
  results: `json.dumps` writes bare `Infinity` / `NaN`, which is not valid JSON.
- **Committed schemas** in `docs/schemas/<Name>.json`, written by `tools/export_schemas.py`; a
  test fails when they no longer match the code.
- **`schema_version`** (`"1"`) on `FrequentistResult`, `BoschlooResult`, `BayesianResult`,
  `ContinuousMetricResult`, `DecisionRiskResult` and `ForecastingResult`, and a
  `"schema_version"` key on the dicts of `run_lin_adjustment`, both SRM checks and both
  interaction methods. JSON written before this version validates as `"1"`.
- **`TypedDict` descriptions of the dict results** in `foe.core.models`: `LinAdjustmentRow`,
  `SrmCheck`, `SrmSegmentRow`, `InteractionTerm`, `InteractionScreenTerm`. The functions still
  return plain dicts.
- **`docs/stability.md`**: what is public, what a major, minor and patch release may change, and
  the JSON encoding.
- Requires `pydantic>=2.8` (was `>=2.0`; the string encoding needs 2.8), and lists
  `typing_extensions`, which Pydantic already installs.

### Added: structured risk flags

Results reported problems only as free text (`warning`, `warnings`, `fit_warnings`), and some
conditions not at all (a sample ratio mismatch, an inferred control, an undefined relative
interval). A program could only find them by parsing English.

- **`RiskFlag`** (`foe.core.models`): a string enum of stable codes, each with a fixed severity.
  Gating (`srm_detected`): resolve before reading the result. Diagnostic (the other 16): the
  result stands, but its reading changes. `RiskFlag.is_gating` and `GATING_FLAGS` give the
  severity.
- **`risk_flags`** on `FrequentistResult`, `BoschlooResult`, `BayesianResult`,
  `ContinuousMetricResult` and `DecisionRiskResult`, and a `"risk_flags"` key (code strings) on
  the dicts of `run_lin_adjustment`, `SRMEngine.calculate_chi_squared`,
  `SRMEngine.diagnose_segments`, `InteractionEngine.run_interaction_analysis` and
  `screen_pairwise_interactions`. Always present, empty when nothing applies, without duplicates
  and in a fixed order.
- New checks behind the codes: `sparse_conversions` (an arm with fewer than 5 conversions or 5
  non-conversions), `control_inferred` (Lin's adjustment without `control_label`),
  `high_false_positive_risk` (`fpr_at_p` above 0.20), `relative_interval_undefined` /
  `relative_interval_unbounded`, `srm_detected` and `segment_srm_detected`. The other codes
  mark conditions that already produced a warning text.
- Every code, its trigger and what to do: `docs/risk-flags.md` (the Risk flags page of the docs).
- Additive: existing fields and warning texts are unchanged. JSON written before this version
  still validates (the field defaults to empty). Code that compares the full key set of a
  result dict will see the new `"risk_flags"` key.

### Added: confidence intervals for relative lift

Relative lift was reported as a point estimate only. A common workaround, dividing the
absolute interval `ci_diff` by the control rate, ignores the uncertainty in the control rate:
at 95% nominal it covers the true lift about 91% of the time at +30% and 83% at +100%, whatever
the sample size.

- **`ci_relative`** and **`ci_relative_method`** on `FrequentistResult` and `BoschlooResult`,
  and in each `run_lin_adjustment` result. Same alpha and direction as `ci_diff`.
  - `run_synthesis` and `run_lin_adjustment` use Fieller's interval (Fieller 1954), which
    excludes 0 exactly when the result is significant. Lin's adjustment includes the
    covariance of the adjusted arm means.
  - `BoschlooEngine` and `run_synthesis`'s 0%/100% fallback use MOVER on the log scale with
    Wilson limits (Zou & Donner 2008), the relative counterpart of Newcombe's interval.
  - None when the relative lift is undefined (control rate 0) or the challenger has no
    conversions; (-inf, inf) when the control rate is too imprecise to bound a ratio.
    `warning` is unchanged: it still reports only the fallback method.
- **`compute_relative_interval`** and **`compute_mover_relative_interval`** in
  `foe.frequentist`.
- **`VizEngine.get_frequentist_forest_plot`** takes `alpha` for its caption (it always said
  95%), accepts None for a missing interval, and documents that intervals must be on the
  relative scale: pass `ci_relative`.
- Validated against R (`r_validation/08_relative_lift_intervals.ipynb`, 55 checks) and gated
  by a coverage test. Derivation: `docs/dev/derivations/relative-lift-intervals.md`.
- The change is additive: existing fields keep their values, and the forest plot's caption
  is unchanged at the default `alpha`.
- **Known limitation** (unchanged, now more visible): JSON has no infinity, so infinite
  interval bounds serialize as `null` and that JSON does not validate back into the model.
  This already applied to one-sided `ci_diff`; it now also applies to an unbounded
  `ci_relative`. The encoding is settled with the result schemas (roadmap A3).

### Fixed

- **`VizEngine.get_interaction_forest_plot`** works again. It still expected the fitted-model
  object of the removed GLM dependency (`params`, `conf_int()`), which no engine has
  returned since the native rewrite. It now takes the per-term list from
  `InteractionEngine.run_interaction_analysis` plus an `alpha` (default 0.05), draws Wald
  intervals (coefficient ± z · std_err), and skips the intercept and terms the data can't
  estimate. Each point also carries the readable `label` next to `raw_label`.
- **`VizEngine.get_sequential_chart_data`** no longer raises `KeyError` on one-sample
  trajectories, which have no `max_visitors` column (`max_visitors` is then `None`). Each
  trajectory record now includes `visitors`, as the code always meant to.
- **`build_binomial` / `build_continuous`** (and so `DataEngine.extract_binomial` /
  `extract_continuous`) apply `filter_type` / `filter_value`. They silently ignored the
  user filter; only the shared-scan builders applied it.
- **Continuous `LIKE` matching**: `build_continuous` and
  `build_continuous_from_shared_scan` now wrap variant strings in `%…%` like every other
  builder. Without the wildcards, `MatchStrategy.LIKE` behaved as an exact match.
- **`SRMEngine.diagnose_segments`** counts a variant with no visitors in a segment as 0
  and tests the segment. It used to skip such segments, so the most extreme mismatch went
  unreported. `expected_ratio` is documented as being in sorted variant-label order, and a
  `ValueError` is raised when it doesn't have one weight per variant (previously every
  segment was skipped and the report came back empty).
- **`BayesianEngine.run_monetary_projection`** raises `ValueError` when `biz_case.aovs`
  has no AOV for a variant label, instead of projecting that arm with an AOV of 0.
- **`SequentialEngine.estimate_remaining_time`** returns 0 visitors and 0 days once the
  LLR has reached the upper bound, instead of negative values.
- **`SequentialEngine.generate_sequential_conclusion`** declares a winner only for a
  positive `observed_diff`, matching the trajectory `status`. (A difference of exactly 0
  can't cross the upper bound, so results don't change in practice.)

### Documentation

- Every docstring was checked against the code it documents and corrected where it had
  drifted, including the continuous decision tree (Games-Howell after Welch's ANOVA on
  non-normal data; Dunn only on the rank-test fallback) and the `run_synthesis` standard
  error formula.

## 2.1.0 (2026-12-10)

### Added: two-part breakdown for zero-inflated per-visitor KPIs

Per-visitor revenue is mostly zeros: about 95% on an example product-page (PDP) export. No single
continuous distribution fits that shape. On the heuristic route, the rank test that was
reported as the distribution test then mainly compares conversion. The mean per visitor
factors exactly into conversion rate × mean spend per buyer, so the engine now tests each
factor separately.

When `unit=PER_VISITOR` and at least `zero_inflation_threshold` of the rows are zero (new
config field, default `0.5`), the result carries a new `two_part` field (`TwoPartResult`):

| Field | Meaning |
|---|---|
| `zero_share` | share of zero rows over all variants |
| `conversion_*`, `conversion_rates` | Pearson's χ² test of equal conversion rates (variants − 1 df; no continuity correction) |
| `spend_*`, `spend_means` | test of means on the positive values only: Welch's ANOVA (`F`) on the heuristic route, Gamma GLM Wald test (`Wald`) on the Gamma route; `None`, with a warning, when a variant has fewer than two buyers or constant spend |

- The primary result (`p_value`, `is_significant`, the winner) is unchanged: the test of
  means per visitor. Neither part names a winner on its own.
- **Heuristic route:** on zero-inflated per-visitor data the rank test is no longer
  reported as the distribution test (`distribution_*` fields are `None`), and a warning
  explains why. The rank test is still the main test when there are fewer than 20 rows or
  Welch's ANOVA can't be computed.
- **Gamma route:** the distribution test and the goodness-of-fit check are unchanged. The
  goodness-of-fit warning now states that zeros are not part of the check: it tests the
  buyers' values only.
- The conclusion gets one more sentence, e.g. "Two-part breakdown (95% of visitors have zero
  purchase_revenue): conversion does not differ significantly (p=0.124); purchase_revenue
  per buyer does not differ significantly (p=0.407)."
- Count KPIs routed to Negative Binomial are not affected, because that model handles the
  zeros itself.

On that PDP export (A/B, n ≈ 74k per variant), the result is unchanged: not
significant per visitor (p = 0.82). Conversion gives p = 0.12 and spend per buyer gives
p ≈ 0.41.

**Consumers:** show `two_part` (conversion and spend-per-buyer rows) on per-visitor revenue
results. On the heuristic route, expect `distribution_p_value` to be `None` for these KPIs.

### Removed: statsmodels and patsy dependencies

`InteractionEngine.run_interaction_analysis` now fits its binomial GLM with FOE's own IRLS
(`foe/stats/glm.py`) and builds the design matrix itself (`foe/interaction/design.py`, the
same columns and names as before for `~ C(t1) * C(t2) * ...`). This was the last use of both
packages, so **`statsmodels` and `patsy` are no longer dependencies of FOE**. Callers that
import them directly need to list them as their own dependencies.

Results callers may notice:

- **Coefficients and standard errors** are those of the maximum-likelihood fit to ~1e-11
  relative (the earlier fit stopped at its convergence tolerance, ~1e-6 to 1e-7). Term names
  (`raw_term`) are unchanged.
- **Separation warning:** a clean fit no longer reports perfect separation. The earlier fit
  flagged every saturated fit, and added a divide-by-zero warning, which is also gone. Real
  separation (a variant combination with a 0% or 100% rate) is still reported.
- **Missing variant combinations:** a term the data can't estimate now has a `nan` coefficient
  and standard error, plus a "not estimable" warning. Before, it was reported as coefficient 0
  with standard error 0.
- **Non-convergence:** reported as a warning, with the number of iterations.

Validation: `r_validation/07_interaction_glm.ipynb` compares against an independent binomial
GLM fit in R; all 93 checks pass.

**Consumers:** an app that uses statsmodels or patsy itself should add them to its own requirements. Any page that shows interaction coefficients
should handle `nan` for terms that can't be estimated.

### Changed: decision-tree route uses a test of means on non-normal data

On the heuristic route (`ContinuousApproach.HEURISTIC`), non-normal data used to go to
Mann-Whitney U (2 variants) or Kruskal-Wallis (3+). Those are rank tests: they ask whether
values in one variant tend to be larger, not whether its average is higher. With equal means
and different shapes they can be highly significant (p = 3e-53 on a synthetic example). On
per-visitor revenue, with mostly zeros, they mostly test conversion. Revenue KPIs almost always
fail the normality check at realistic sample sizes, so this was the usual outcome for revenue.

Non-normal data now goes to **Welch's ANOVA** (a test of means; for 2 variants it equals Welch's
t-test). With 3+ variants the post-hoc is **Games-Howell**, not Dunn. The rank test is still run
and reported as the distribution test, which never names a winner.

| Field | Before (non-normal) | Now |
|---|---|---|
| `test_name` | `Mann-Whitney U` / `Kruskal-Wallis` | `Welch's ANOVA` (`is_normal` is `False`) |
| `test_statistic_name` | `U` / `H` | `F` |
| `effect_size_name` | `rank_biserial` / `eta_squared_h` | `partial_eta_squared` |
| `posthoc_test_name` | `Dunn (Bonferroni)` | `Games-Howell` |
| `distribution_test_name`, `_statistic`, `_p_value`, `_is_significant` | — | the rank test |
| `distribution_effect_size`, `distribution_effect_size_name` (new) | — | `rank_biserial` / `eta_squared_h` |

- The rank test stays the main test, with a warning, when there are fewer than 20 rows (too few
  to test normality) or when Welch's ANOVA can't be computed (e.g. a variant with zero variance).
- The ANOVA, Welch and Negative Binomial branches are unchanged, except that the conclusion now
  names the variant with the highest mean when ANOVA or Welch is significant.
- When only the rank test is significant, the conclusion says the distributions differ (values
  in some variants tend to be larger) and that no winner can be named.
- `generate_continuous_conclusion` has a new optional `distribution_difference` phrase.

On the A/B export from the Gamma bug report, the result is unchanged: not significant (per
visitor p = 0.89, per transaction p = 0.22; before, Mann-Whitney gave 0.06 and 0.32).

Validation: notebook 04 re-implements the new decision tree in R (Welch's ANOVA, with the
rank tests as the distribution test). It now has 317 checks, all passing.

**Consumers:** for most revenue KPIs, `test_name` changes from Mann-Whitney U to Welch's ANOVA.
Show `distribution_p_value` alongside, as on the Gamma route, and update any page text that
describes the non-normal branch as non-parametric.

### Changed: Gamma route `p_value` is now a test of means

`run_comparison_suite` with `approach=ContinuousApproach.GAMMA_GLM` used to report a
likelihood-ratio test that gives every variant its own Gamma shape and scale (and conversion
rate per visitor). That test is significant when only the shape or spread of the revenue
distribution differs, even at the same average, so a variant with the same RPV or AOV could
be reported as a significant winner.

`p_value`, `is_significant` and `test_statistic` on the Gamma route now come from a **Wald test
of equal means** in a Gamma GLM with log link and one shared dispersion. The dispersion is the
Pearson estimate (McCullagh & Nelder 1989).

- `per_transaction` tests the mean order value per variant.
- `per_visitor` tests the mean per visitor (conversion × spend, the two-part hurdle mean),
  with the two parts combined by the delta method.

On the A/B export from the bug report (winsorized, central 99%), the per-visitor p-value goes
from 0.00042 to 0.89, and the per-transaction p-value from 0.00067 to 0.19.

What callers see:

| Field | Before | Now |
|---|---|---|
| `test_name` | `Gamma GLM (Likelihood Ratio Test)` / `Two-Part Hurdle (Likelihood Ratio Test)` | `Gamma GLM (Wald test of means)` / `Two-Part Hurdle (Wald test of means)` |
| `test_statistic_name` | `LR` | `Wald` (chi² with variants − 1 df) |
| `p_value`, `is_significant` | distribution LRT | test of means |
| `posthoc_results` (3+ variants) | LRT vs control, `statistic_name="LR"` | Wald z vs control, `statistic_name="z"` (positive when the treatment's mean is higher), `mean_diff` populated; Bonferroni as before |
| `posthoc_test_name` | `… LRT vs control (Bonferroni)` | `… Wald test of means vs control (Bonferroni)` |

New fields on `ContinuousMetricResult` (all `None` outside the Gamma route):

- `distribution_test_name`, `distribution_test_statistic`, `distribution_p_value`,
  `distribution_is_significant`: the previous LRT, renamed to the distribution test. It answers
  "do the revenue distributions differ in shape or spread?" and is never used to name a winner.
  It is `None`, with a warning, when a variant cannot be fit.
- `gof_p_values`: per variant, the Kolmogorov-Smirnov p-value of its positive values against its
  own fitted Gamma (variants with 20+ positive values). A warning is added when any is below 0.05,
  because the distribution test is sensitive to a misfit. The test of means is not, because its
  dispersion is estimated from the data.

Conclusion text (`conclusion`, `generate_continuous_conclusion`):

- When the test of means is significant, the conclusion names the variant with the highest mean
  instead of "Review the summary statistics to identify the winning group".
- When only the distribution test is significant, it says the distributions differ in shape or
  spread, and that no winner can be named.
- `generate_continuous_conclusion` has new optional parameters `highest_mean_label`,
  `distribution_test`, `distribution_p_value` and `alpha`. Existing calls are unchanged.

Business case:

- `generate_monetary_conclusion` no longer calls an effect significant when its own plausible
  range includes zero. It adds "treat as directional" instead.
- `run_business_case`'s `significance_by_variant` should come from the test of means
  (`is_significant`, or the post-hoc's `is_significant` per variant), never from
  `distribution_is_significant`.

New functions on `ContinuousMetricEngine` (module `foe.continuous.gamma_means`):
`fit_gamma_means`, `gamma_means_test`, `gamma_means_posthoc`, `gamma_goodness_of_fit`. Also new:
`foe.stats.distributions.gamma.cdf` and `foe.stats.goodness_of_fit.ks_one_sample`.

Unchanged: `fit_gamma` / `gamma_mle`, `fit_unit_model` and `run_gamma_posthoc` (the
distribution-test post-hoc, still callable directly).

Validation: `r_validation/04_continuous_metrics.ipynb` checks the test of means, its post-hoc and
the goodness-of-fit p-values against R (`glm`, `ks.test`). It now has 303 checks, all passing.

**Consumers:** bump the pinned FOE commit, then show `distribution_p_value` next to `p_value` on
the user-level analysis and automation pages. Any text that describes the Gamma route as a
likelihood-ratio test needs updating too.
