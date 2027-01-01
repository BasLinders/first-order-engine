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
| `trigger_imbalance` | gating | `AnalysisResult` (with `analyze(dilution=...)`) | the share of assigned users who triggered differs between arms (χ² test of independence of arm and triggering, p < 0.01): the change itself moved who triggers, so the triggered users of the arms are not comparable and the triggered comparison is biased | Find out why triggering differs (a trigger decided after the change can act, logging that differs between arms). Until then read the comparison of all assigned users, not the triggered one. |
| `blank_outcome_imbalance` | gating | `UnitCheck` (`check_units(outcome_cols=[...])`) | an outcome is missing for a larger share of units in some variant than in others (χ² test of independence, or Boschloo's exact test when an expected count is below 5; p < 0.01) | The units whose outcome is known are no longer comparable between the variants. Find out why values go missing. If missing means that nothing happened (no order), fill in 0 and check again. |
| `covariate_imbalance` | gating | Lin's adjustment and the cross-fitted adjustment (every row; the latter checks the model's inputs) | the covariates' means differ across the arms (Mahalanobis distance of the mean differences with the covariance of all rows, χ² with p·k degrees of freedom, p < 0.001; missingness indicators included). Under randomization this is rare, so a covariate was probably measured after assignment and moved by the change, or the assignment is broken; the adjusted effect is then biased | Use only covariates fixed before assignment (pre-period metrics, attributes at entry). Check the assignment as for an SRM. Until then read the unadjusted comparison. |
| `covariate_leakage_suspected` | gating | Lin's adjustment and the cross-fitted adjustment (every row) | some covariate equals the outcome on every row of an arm, or the covariates explain 99% or more of the outcome's variance in the control arm: a covariate is probably the outcome, or computed from it, and the adjustment absorbs the effect | Remove the covariate. A prediction covariate (CUPAC) must come from a model trained without the experiment's outcomes. |
| `insufficient_variance` | diagnostic | `FrequentistResult`, `SampleTestResult`, `ContinuousMetricResult` (ratio test), `SequentialMeanTrajectory`, `GroupSequentialMeanTrajectory` | both arms at 0% or 100% conversion, so the unpooled standard error is 0; the score test then gives p = 1 for identical arms, and its intervals stay defined. On a `SampleTestResult`: all values (or paired differences) are equal, so the t-test has no standard error and `p_value`, `ci` and `statistic` are None. On the ratio test (`unit_col`): every unit has the same ratio in every arm, and the p-value is 1. On a sequential test of a mean or ratio: no look has a variance (fewer than 2 units, no orders, or the same value for every unit in both arms), so no look could cross | Prefer `BoschlooEngine` (exact) for counts this extreme. For a sample test, check that the values are what you meant to test. |
| `sparse_conversions` | diagnostic | `FrequentistResult`, `GroupSequentialTrajectory`, `SampleTestResult` | an arm has fewer than 5 conversions or 5 non-conversions (for a trajectory: at its last look; for one rate: fewer than 5 events or non-events; for paired rates: fewer than 5 discordant pairs), where the normal approximation is suspect | Prefer `BoschlooEngine` for a fixed-horizon test, `method="exact"` for one rate or paired rates, or collect more data. |
| `relative_interval_undefined` | diagnostic | Lin's adjustment | the relative lift exists but has no interval (`ci_relative` is None): Lin's standard error is undefined. `run_synthesis`'s score interval is defined whenever the control has a conversion, and `BoschlooResult`'s exact interval always | Report the absolute difference and `ci_diff`. |
| `relative_interval_unbounded` | diagnostic | same, and `ContinuousMetricResult` (ratio test, Welch's and the standard ANOVA) | `ci_relative` is (-inf, inf): the control mean is too imprecise to bound a ratio (Fieller's interval of Lin's adjustment on a continuous outcome). On a `ContinuousMetricResult`: a `mean_comparisons` row's `ratio_ci_low` and `ratio_ci_high` are -inf and inf | Report the absolute difference, or collect more control data. |
| `control_inferred` | diagnostic | Lin's adjustment | `control_label` was omitted, so the alphabetically first label was used as the control | Pass `control_label` explicitly. |
| `high_false_positive_risk` | diagnostic | `DecisionRiskResult` | the false-positive risk at the observed p-value (`fpr_at_p`) is above 0.20 | Treat the win as provisional: replicate it or collect more data. |
| `fixed_horizon_peeking` | diagnostic | `FrequentistResult`, `BoschlooResult`, Lin's adjustment, `ContinuousMetricResult` | a `look_id` was given: the data are being analyzed more than once, and a fixed-horizon p-value and interval do not keep their error rate under repeated looks | Use the sequential or group-sequential engine for repeated looks, or drop `look_id` for the single pre-planned analysis. |
| `segment_srm_detected` | diagnostic | rows of `SRMEngine.diagnose_segments` | that segment's traffic split differs from the expected one. Segments are tested without a multiple-testing correction, so some fail by chance | Use it to locate the cause of an overall SRM, not as a verdict on its own. |
| `primary_test_failed` | diagnostic | `ContinuousMetricResult` | the global test (the Gamma test of means, or Welch's test on a count KPI) could not be computed and was reported as non-significant | Do not read the p-value as evidence; see `warnings` for the cause. |
| `secondary_test_failed` | diagnostic | `ContinuousMetricResult` | the distribution test, the two-part spend-per-buyer test or a post-hoc could not be computed | The primary result stands; the missing part is listed in `warnings`. |
| `rank_test_fallback` | diagnostic | `ContinuousMetricResult` | a rank test replaced the test of means (too few rows to test normality, or Welch's ANOVA failed). It compares typical values, not means | Do not report a winner on the mean (revenue per visitor, order value). |
| `poor_distribution_fit` | diagnostic | `ContinuousMetricResult` | Gamma route: a variant's positive values fit the Gamma distribution poorly (Kolmogorov-Smirnov p < 0.05) | The test of means stays valid; the distribution test does not. |
| `posthoc_not_run` | diagnostic | `ContinuousMetricResult` | the global test is significant with 3+ groups, but no `control_label` was given for the comparisons | Pass `control_label` to get per-variant comparisons. |
| `orders_not_clustered` | diagnostic | `ContinuousMetricResult`; `BayesianResult` of `run_mean_analysis` per transaction (always: it takes no `unit_col`) | per transaction without `unit_col`: every order row is taken as an independent unit. Orders of one buyer are correlated, so with repeat buyers the test rejects too often (up to 35% at a nominal 5%, below) | Do not read the p-values or intervals when a buyer can place more than one order: they are too narrow. Pass the randomisation unit's id as `unit_col` (the user id of the export); the engine then tests the ratio of totals with the delta method. Only when every buyer has one order does the result stand as it is. For the Bayesian model, analyse revenue per visitor instead. |
| `separation` | diagnostic | each term of `InteractionEngine.run_interaction_analysis` | a variant combination at 0% or 100% conversion (or fitted probabilities numerically 0 or 1): the estimates drift to infinity | Do not read the coefficients or p-values; use `screen_pairwise_interactions`. |
| `not_converged` | diagnostic | each term of `run_interaction_analysis` | the fit stopped at the iteration cap without separation | Treat the estimates as unreliable. |
| `term_not_estimable` | diagnostic | that term of `run_interaction_analysis` | the term's variant combinations have no data, so it was left out of the model | The term has no estimate; the others are unaffected. |
| `continuity_correction_applied` | diagnostic | terms of `InteractionEngine.screen_pairwise_interactions` | a variant combination of the pair is at 0% or 100%, so 0.5 was added to every combination | Treat that pair's estimates with caution. |
| `methods_disagree` | diagnostic | `AnalysisResult` (with `analyze(sensitivity=[...])`) | a sensitivity check's verdict (benefit, harm or none) differs from the primary's for some challenger, both judged at the primary's one-tail level. The primary's comparisons and recommendation are unchanged | The conclusion depends on the method: the data are near a threshold, or the methods' assumptions matter here (small counts, unequal arms). Report the primary and say that the check disagrees; do not switch to the method that agrees with you. |
| `metric_added_post_hoc` | diagnostic | `AnalysisResult` (with `analyze(plan=...)`) | the metric analysed (`metric=`) is not the plan's `primary_metric` | The metric was chosen after the plan: report it as exploratory, next to the planned metric's result. |
| `method_changed` | diagnostic | same | the primary method differs from the plan's | Report the planned method's result, or say why the method changed and that it changed after the plan. |
| `alpha_changed` | diagnostic | same | alpha differs from the plan's | Judge the comparisons at the planned alpha, or say why it changed. |
| `options_changed` | diagnostic | same | an option of the method differs from the plan's (alternative, priors, τ, cap, spending function, reduction factor, draws), or a ROPE is given that the plan does not have; `plan_check.deviations` names each | A one-sided test chosen after seeing the direction doubles the false-positive rate, and a ROPE chosen after the data can be fitted around the interval: report the planned options, or say why they changed. |
| `arms_changed` | diagnostic | same | variants were added, dropped or reordered (another control), or `expected_split` differs from the plan's | Dropping arms after the data inflates false positives, and a split changed after an SRM can hide it: analyse the planned arms and split, or say why they changed. |
| `stopped_before_plan` | diagnostic | same (a fixed, exact or Bayesian plan, whatever method was used) | the arms together have fewer visitors than the plan's `planned_visitors` | Stopping a fixed-horizon test early inflates false positives, and so does switching to another method at that point. Keep collecting data; when the plan's method or the method used is fixed or exact, the recommendation is `continue_collecting_data`. |
| `guardrail_inconclusive` | diagnostic | `AnalysisResult` (with `analyze(guardrails={...})`), and the `risk_flags` of that `GuardrailMetric` | a guardrail's interval for some challenger contains its margin −m, so neither non-inferiority nor a regression is shown | Keep collecting data before shipping: with `recommend=True` a ship becomes `continue_collecting_data`. A guardrail shown to have regressed (`regressed`) turns the recommendation into `do_not_ship`, or `stop_and_rollback` under a sequential method. |
| `weak_instrument` | diagnostic | `AnalysisResult` (with `analyze(exposure=...)`) | some challenger's `complier_effect` interval is (-inf, inf): its exposure rate is not significantly above the control's at the interval's level (`first_stage_f` at most z²), so the data cannot bound the effect on the exposed users. The test of no effect is still the primary's | Read the primary's effect on all assigned users; to estimate the effect on the exposed, expose more users or log the trigger in every arm. |
| `trigger_complement_effect` | diagnostic | `AnalysisResult` (with `analyze(dilution=...)`) | the untriggered users of some challenger differ from the control's (two-sided score test, p below the primary's per-comparison level): the change may act beyond the trigger, and the site-wide effect, which assumes it does not, may be off | Check whether the trigger covers every user the change can reach; widen it, or read the comparison of all assigned users for the site-wide effect. |
| `many_covariates` | diagnostic | Lin's adjustment; the cross-fitted adjustment for the prediction and its linear covariates, not the model's inputs | the covariates (with missingness indicators) number more than the square root of the smallest arm's rows, minus 1: beyond the range where Lin's estimator is shown to be normal (Lei & Ding 2021). HC3 keeps the interval valid but wide, and the adjustment can cost more than it explains (`variance_ratio` above 1) | Keep the few covariates that predict the outcome best (the same metric in the pre-period first), or collect more rows. |
| `cross_arm_units` | diagnostic | `UnitCheck` (`check_units`, `check_unit_counts`) | some unit was seen in two or more variants (`cross_arm_units`, `cross_arm_share`, and `seen` per combination) | In an A/A test: the assignment is faulty. Otherwise find the cause (a changed split, cleared cookies, a second device); an effect analysed by one variant per unit is diluted by up to the share seen in several. Dropping these units can bias the comparison. |
| `duplicate_units` | diagnostic | same, with `one_row_per_unit=True` | some unit has several rows in one variant | Sum or deduplicate to one row per unit before a test that takes rows as independent. A very large `largest_unit_rows` can be a placeholder id. |
| `blank_unit_ids` | diagnostic | same | some rows of a variant have no unit id | These rows cannot be assigned to anyone. Compare `arms[].blank_unit_rows`: many more in one variant points at its tracking. |
| `resampled_rate_above_alpha` | diagnostic | `AACheck` (`aa_check(resamples=...)`) | with the units assigned at random, the test on some metric rejects more often than alpha (exact binomial test at 0.01; `resampling[].is_above_alpha`) | The test's p-values are too small on these data; the setup is not at fault. With `resample_per="row"`: test one value per unit instead of rows. Otherwise the metric is skewed and the split unequal, or the sample small: split equally or collect more. |
| `low_effective_sample_size` | diagnostic | `BayesianResult`, the rows of `run_monetary_projection` | the Kish effective sample size of the weighted posterior draws is below 1,000, so few draws carry the weight and the Monte Carlo standard errors can understate the error. With a normal `LiftPrior` it means the data lie far outside what the prior allows. With a `MixtureLiftPrior` the draws follow the posterior even under such conflict, and the flag is rare: in the calibration modules at most 1.3% of the reports of 0.95 or more carried it. It can appear with a hand-built mixture of many scales and three or more challengers | Read the effect from the data (a frequentist interval) and check the lift prior: with a prior from `estimate_lift_prior`, a large effect can be real or the history can be too short to describe it. For a normal prior, a wider prior removes the flag; for a mixture, more `n_samples` or fewer scales. |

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
| lognormal (σ 1 and 1.5), covariate-adjusted, arms of equal size | `run_lin_adjustment` | at most 5.0% |
| lognormal (σ 1 and 1.5), covariate-adjusted, arms 1 : 4 or 4 : 1 | `run_lin_adjustment` | up to 7.6% with 200 control rows, 7.7% with 1,000 |
| per visitor, daily looks, equal arms and equal tails (lognormal σ up to 1.5, Lomax up to 0.4) | `SequentialEngine.process_mean_trajectory` (mSPRT) | at most 2.4% |
| per visitor, daily looks, equal arms, the arms' tails differ (σ 0.75 and 1.5) | mSPRT | up to 7.6% |
| per visitor, daily looks, the challenger a quarter of the control, equal tails | mSPRT | up to 6.3% |
| per visitor, daily looks, a quarter of the control and the heavier tail in it | mSPRT | 27.3% at 200 control visitors a day, 19.5% at 2,000, 9.9% at 10,000 |
| per visitor, daily looks, equal arms and equal tails | `GSDEngine.process_mean_trajectory` | 3.9%–5.4% |
| per visitor, daily looks, equal arms, the arms' tails differ | group-sequential | up to 10.6% |
| per visitor, daily looks, a quarter of the control, equal tails | group-sequential | 10.4% at 200 a day, 7.6% at 2,000, 6.5% at 10,000 |
| per visitor, daily looks, a quarter of the control and the heavier tail in it | group-sequential | 26.2% at 200 a day, 13.2% at 2,000, 8.1% at 10,000 |
| revenue per order (ratio of totals), daily looks, equal buyers per arm | mSPRT; group-sequential | each side at most 0.9%; each side 1.9%–2.9% |
| revenue per order, a quarter of the buyers in the challenger | mSPRT; group-sequential | one side up to 7.0% at 10 buyers a day (2.5% at 200); one side 13.0% at 10, 8.1% at 50, 5.7% at 200 |
| per visitor, daily looks, adjusted for pre-period revenue (one covariate), equal arms | mSPRT; group-sequential | at most 0.5%; 3.7%–5.3% |
| per visitor, daily looks, adjusted for pre-period revenue, a quarter of the control | mSPRT; group-sequential | at most 0.8%; up to 10.4% at 200 control visitors a day, 7.8% at 1,000 (unadjusted on the same data 10.2%) |
| per visitor, lognormal (σ 1 and 1.5, or 0.75 and 1.5), equal arms or a quarter of the control | `BayesianEngine.run_mean_analysis` (route chosen: "lognormal" in 93–95% of experiments); each side of P(beat control), ≥ 0.95 and ≤ 0.05 | 2.5%–5.8% |
| per visitor, lognormal, the same cells, with `route="normal"` forced | Bayesian, the model on the values | one side up to 19.7% with a quarter of the control and the heavier tail in it, 10.9% with equal arms and unequal tails |
| per visitor, Lomax (shape 0.3), equal arms | Bayesian (route "normal" chosen in most experiments) | each side at most 5.1% |
| per visitor, Lomax (shape 0.3), a quarter of the control | Bayesian | one side 7.1% at 2,000 control visitors, 7.0% at 20,000 |

The error is largest when the smaller arm has the heavier tail, and shrinks as the arms grow; the
Gamma route also errs with equal arms when they are small and the tail is heavy. To
limit it: plan arms of similar size, prefer the heuristic route for revenue, and with few buyers
per arm (tens) treat a significant result on a revenue mean as provisional. The rates per design
are in the [derivation note](dev/derivations/continuous-means.md), §4.6.

A sequential test looks at every day's sample, so it tests the smallest samples, where the skew
is largest, and it errs more than the fixed-horizon test of the same data. The sequential rows
above use Welch's variance (the delta-method variance for a ratio) with an MDE of 10% or 30% of
the mean; a larger MDE gives the mSPRT more false positives. With equal arms and
equal tails both tests keep their level. Equal arms alone are not enough: with the same mean but a
heavier lognormal tail in one arm the rates reach 7.6% and 10.6% at 200 control visitors a day, and
4.4% and 6.3% at 10,000. With equal arms and equal tails their intervals cover: the mSPRT's always-valid interval misses the true
difference at some look in at most 2.0% of experiments, the group-sequential test's repeated
intervals in 3.5%–5.3% (difference and relative lift), at a true lift of 10% per visitor. Plan revenue
tests with equal splits. The rates per design are in the
[derivation note](dev/derivations/sequential-means.md), §7.

When the arms must differ in size, `PretestEngine.calculate_tail_sample_size` plans the size at
which each tail of Welch's test stays within a chosen share of its nominal level, from the
metric's skewness. With equal arms the leading term of the error vanishes and it returns 0. The
size is first order: in the calibration cells at 1:4 and 1:9 the tail error at the planned size
reached up to 1.3 times the tolerance. A skewness estimated from a history of a heavy-tailed
metric is too low until the history has drawn the tail, so the size is then a lower bound
([derivation note](dev/derivations/tail-sample-size.md)).

## Checking the setup with an A/A test

In an A/A test the testing tool runs two identical variants, so every difference is chance or a fault.
`aa_check` reads its rows, from any analytics tool or warehouse:

```python
from foe.analysis import aa_check

aa = aa_check(
    rows, variant_col="variant", unit_col="user_id",
    metrics=["revenue", "converted"],
    zero_if_missing=["revenue"],  # no order means 0, not unknown
    resamples=2000, seed=1,       # optional
)
aa.status, aa.conclusion
```

| `status` | Meaning | What to do |
|---|---|---|
| `problem_found` | the variants' sizes do not fit the split, values are missing more often in one variant, or users were seen in several | find the cause and repeat |
| `difference_found` | only a metric differs, which chance does in 5% of correct setups | repeat before changing anything |
| `no_problem_found` | neither | read `smallest_detectable_loss`: a smaller loss of users could go unnoticed |

Include the users on whom nothing happened: without them a mean per user is a mean per buyer. The same
call with `period="pre_period"` reads what an experiment's users did before it started, where users in
several variants are reported but do not decide the status.

With `resamples`, the users are assigned at random again and again and the test is repeated.
`resampling[].rate` is the share of these that find a difference and should be near `alpha`.

## Users in several variants

An export that keeps each user's first exposure hides the users who saw more than one variant.
`check_units` finds them in rows. Without exporting rows, `check_unit_counts` takes the number of
users per combination of variants:

```python
from foe.analysis import check_unit_counts

check = check_unit_counts([
    {"variants": ["A"], "units": 49800},
    {"variants": ["B"], "units": 50100},
    {"variants": ["A", "B"], "units": 100},
])
check.cross_arm_units, check.cross_arm_share  # 100, 0.001
```

For GA4 in BigQuery, `DataEngine.extract_variants_seen` returns these records. For another warehouse,
collect each user's distinct variants and count the users per collection, for example:

```sql
SELECT variants, COUNT(*) AS units
FROM (
  SELECT user_id, STRING_AGG(DISTINCT variant, ',' ORDER BY variant) AS variants
  FROM exposures
  GROUP BY user_id
) AS per_user
GROUP BY variants
```

Split `variants` on the comma to get each record's list.

## Revenue per visitor from sums

`ContinuousMetricEngine.mean_test_from_sums` tests a mean per visitor without the rows, from sums a
query can compute per variant:

```python
from foe.core.models import MeanSums

control = MeanSums(
    label="A", units=20000, positive_units=1000, sum=51200.0, sum_sq=5.9e6,
    sum_log=3580.0, sum_log_sq=13500.0, sum_log_cube=53230.0, sum_log_fourth=218270.0,
)
ContinuousMetricEngine.mean_test_from_sums([control, challenger], kpi="revenue")
```

`units` counts every visitor and `positive_units` the buyers. The sums are over each visitor's
total, so a visitor with two orders adds (y₁ + y₂)² to `sum_sq`; the logs are natural logs of the
positive totals. The test is the lognormal test of means when every variant's positive totals pass
the lognormality check, and Welch's test otherwise; `route` and `route_reason` say which and why.
Without the four sums of logs it is always Welch's test. Naming a `route` skips the check: decide
that before seeing the data.

Measured with equal means at a nominal 5%, 5% buyers and 10,000 or 80,000 control visitors
(calibration module `test_mean_test_rates`): at most 5.6% on lognormal spend. On spend that is not
lognormal, at most 5.4% with equal arms and 7.6% with a challenger a quarter of the control's size,
nearly all of it finding the smaller arm worse. Split revenue tests equally
([design note](dev/design/continuous-primary.md), §4).

`analyze()` takes the same sums in `values`, with `visitors` as `units` and `conversions` as
`positive_units`, and makes the mean per visitor the primary:

```python
result = analyze(
    variants=["A", "B"], visitors=[20000, 20000], conversions=[1000, 1040],
    values=[
        {"sum": 51200.0, "sum_sq": 5.9e6, "sum_log": 3580.0, "sum_log_sq": 13500.0,
         "sum_log_cube": 53230.0, "sum_log_fourth": 218270.0},
        {"sum": 55100.0, "sum_sq": 6.4e6, "sum_log": 3744.0, "sum_log_sq": 14190.0,
         "sum_log_cube": 56205.0, "sum_log_fourth": 231455.0},
    ],
    recommend=True,
)
```

The methods are `fixed`, `bayesian`, `sequential` and `group_sequential`. For the last two every
look also has the `sum` and `sum_sq` of the visitors' totals up to its date, and the latest look must
equal the variant's `values`:

```python
result = analyze(
    variants=["A", "B"], visitors=[20000, 20000], conversions=[1000, 1040],
    values=[{"sum": 51200.0, "sum_sq": 5.9e6}, {"sum": 55100.0, "sum_sq": 6.4e6}],
    looks=[
        {"date": "2026-03-01", "variant_name": "A", "visitors": 10000, "conversions": 495,
         "sum": 25100.0, "sum_sq": 2.8e6},
        {"date": "2026-03-01", "variant_name": "B", "visitors": 10000, "conversions": 515,
         "sum": 27300.0, "sum_sq": 3.1e6},
        {"date": "2026-03-02", "variant_name": "A", "visitors": 20000, "conversions": 1000,
         "sum": 51200.0, "sum_sq": 5.9e6},
        {"date": "2026-03-02", "variant_name": "B", "visitors": 20000, "conversions": 1040,
         "sum": 55100.0, "sum_sq": 6.4e6},
    ],
    method="sequential", options={"tau": 0.25 ** 2},  # an MDE of 0.25 per visitor
    recommend=True,
)
```

`sum_sq` squares each visitor's total to date, so it is not the running sum of the daily squares when
visitors return. The sequential methods always use Welch's variance and have no lognormal version:
sums of logs are not needed and not used. They err more than the fixed test on heavy tails (the
table above), which is one more reason to split equally.

Read the effect from `comparisons` and the sample means from
`arms[].mean`: `arms[].rate` is the share of buyers, which can move the other way. A plan for
such a test has `metric_kind="mean"`. It needs the sums of logs, unless its options fix
`route="normal"`: otherwise leaving them out after seeing the data would choose the test.

## Orders of the same buyer

Per transaction, a revenue export has one row per order, and a buyer with several orders adds
several rows. Their order values are correlated (big spenders place big orders), so a test that
takes every row as independent understates the variance. Without `unit_col` the result carries
`orders_not_clustered`. With `unit_col` (the randomisation unit, e.g. `variant_user_pseudo_id`) the
engine tests the ratio of totals per variant, total revenue over total orders, with the delta
method (Deng, Knoblich & Lu 2018), which takes the buyer as the unit:

```python
config = ContinuousMetricConfig(kpi="purchase_revenue", unit_col="variant_user_pseudo_id",
                                control_label="A")
ContinuousMetricEngine.run_comparison_suite(df, config)
```

With aggregates, `ContinuousMetricEngine.ratio_test_from_sums` takes six sums per variant
(`RatioSums`: buyers, sum of revenue, sum of orders, and the sums of their squares and product
over buyers) and gives the same result. Per visitor, `unit_col` sums each unit's rows first, with
a missing value as 0.

Measured at a nominal 5% with equal arms (calibration module `test_ratio_metrics`; buyers with
mostly one order, one or two, or a long tail with a mean of 4; σᵤ the spread of the buyer effect
on the log order value):

| Test | Buyers an arm | False positives |
|---|---|---|
| without `unit_col`, no buyer effect (σᵤ 0) | 50–1,000 | 3.5–5.4% |
| without `unit_col`, σᵤ 1, mostly one order | 50–1,000 | 6.5–8.4% |
| without `unit_col`, σᵤ 1, long tail of repeat orders | 50–1,000 | 32–36% |
| with `unit_col`, every world | 50–5,000 | each tail 1.8–3.0% (two-sided 4.0–5.5%) |
| with `unit_col`, three or four arms vs the control (Bonferroni) | 50–1,000 | 3.4–4.4% |

With a true lift of 5%, the 95% intervals miss in 4.4–5.7% of experiments (the difference) and
4.4–5.6% (Fieller's interval for the relative lift) from 50 buyers an arm. The test needs the
id of the unit that was randomised: a finer one (sessions while users were randomised) understates
the variance again. The [derivation note](dev/derivations/ratio-metrics.md) has the method and the
decisions.

## Lin's adjustment with arms of unequal size

No code is raised for this. Since C1.13 `run_lin_adjustment` tests a binary outcome with a
skewness-corrected score, so arms of unequal size keep the error rate: at a nominal 5% the
calibration grid's false-positive rate is at most 5.3% (it was up to 19.6% with 0.5 expected
conversions in the smaller arm), and each tail of `ci` and `ci_relative` misses at most 3.1% at a
nominal 2.5%, at about 3 expected conversions in the smaller arm. Its standard error also
carries the variance of the covariate mean, so `ci` covers the effect in the population when a
variant changes how the outcome depends on the covariate. Heavy-tailed continuous outcomes
remain as in the table above. The rates per design are in the
[calibration note](dev/design/calibration-gate.md), §9, and the method in the
[derivation note](dev/derivations/lin-unequal-arms.md).

## Bayesian decision rules

No code is raised for this yet. `BayesianEngine` calls a challenger "Likely better" when
`prob_beat_control` is at least 0.95 and "Likely worse" when it is at most 0.10 (up to 3.3.0:
"Strong Winner" and "Clear Loser"). Since C1.15 every arm keeps a Beta(1, 1) prior and every
challenger's log lift gets a normal prior, N(0, 1) unless you pass another, which ties the arms
together. History passed as `history=History(conversions, visitors, weight)` is split between the
arms in proportion to their visitors. When the arms do not differ, "Likely better" then appears in
at most 5.25% of experiments with one challenger, for any split of visitors on the calibration
grid (base rates 1–20%, 50 to 80,000 visitors an arm), and in at most 5.0% with history whose rate
has drifted from the true one. Before C1.15 the smaller arm won too often: up to 8.4% without a
lift prior, and 10–80% with an informed prior after a drift. Cases that remain:

| Case | "Likely better" when nothing changed |
|---|---|
| Three challengers, default prior, equal arms, 5% base rate | about 11% that at least one is called "Likely better" (10.5% at 1,000 visitors an arm, 11.3% at 5,000) |
| Lift prior +20% / narrow | 13–100%: the prior alone is above 0.95 |
| A `beta_prior` with many pseudo-observations, e.g. `get_informed_beta_prior` (deprecated) given as `beta_prior`: 10,000 at 3%, true rate 2.7%, 1 : 4 split | up to 10% at 50,000 and 12,500 visitors: the prior is shared by the arms; pass `history=` instead |

Check `prior_prob_positive_lift` before reading a result under a lift prior, and with several
challengers read `prob_being_best` rather than each challenger's `prob_beat_control`.
With several challengers the conclusion says that its probabilities are not corrected for
multiplicity. `run_monetary_projection` quotes the expected gain and the expected loss in every
conclusion; up to 3.3.0 it called a result an "Asymmetric Bet" when the gain was more than three
times the loss, which happened in 21–32% of experiments with no difference.

#### What the probabilities mean

`prob_beat_control` and `prob_being_best` are probabilities under the priors used, and they are
calibrated under those priors: among the experiments whose data come from them, a report of 80% is
right about 80% of the time (calibration module `test_bayesian_reliability`, every bin within
4 standard errors). When your experiments' true effects are much smaller than the lift prior
allows, the probabilities are overconfident. With a control rate of about 3% and true lifts drawn
from N(0, τ) on the log scale, analysed with the default N(0, 1) prior:

| True lifts (τ) | Visitors an arm | Reports of 95% or more that are right |
|---|---|---|
| about ±2% (0.02) | 5,000 | 66% |
| about ±2% (0.02) | 50,000 | 83% |
| about ±5% (0.05) | 5,000 | 81% |
| about ±5% (0.05) | 50,000 | 98% |
| about ±15% (0.15) | 5,000 | 96% |

The narrow prior (σ 0.10) at τ 0.02 and 50,000 visitors: 90%. A prior as wide as the real spread
of your experiments' effects repairs most of this; `estimate_lift_prior` fits one from past
experiments (below). The [design note](dev/design/calibrated-statements.md) has the method.

#### A lift prior from past experiments

`estimate_lift_prior(past_experiments)` takes one row of counts per past challenger-control
comparison on the same metric, (control conversions, control visitors, challenger conversions,
challenger visitors), at least 10 rows, and returns a `MixtureLiftPrior`: a zero-centred mixture
of normals on 22 fixed scales (0.001 to about 1.45 on the log lift), with the weights that make
the past experiments most likely once each one's own noise is taken out. Pass it as `lift_prior=`
(or in `BayesianOptions`). It favours neither direction (`prior_prob_positive_lift` is 0.5).

```python
from foe.bayesian import BayesianEngine, estimate_lift_prior

prior = estimate_lift_prior(past)          # rows of (x0, n0, x1, n1)
BayesianEngine().run_probability_analysis(data, lift_prior=prior)
```

Measured by the engine at 50,000 visitors an arm (calibration modules `test_lift_prior_history`
and `test_lift_prior_history_reference`): the share of reports of 95% or more that are right, and
in parentheses how many experiments in 1,000 get one. The default N(0, 1) prior's share is in the
last column (derivation note, §5.1).

| True log lifts | 10 past experiments | 30 | 100 | Default prior |
|---|---|---|---|---|
| N(0, 0.02) | 0.886 (6.3) | 0.931 (4.8) | 0.941 (3.1) | 0.85 |
| N(0, 0.05) | 0.981 (77) | 0.988 (96) | 0.987 (106) | 0.965 |
| N(0, 0.15) | 0.997 (332) | 0.992 (338) | 0.998 (342) | 0.994 |
| 0.005 · t, 1.3 degrees of freedom (fat tails) | 0.899 (8.8) | 0.950 (6.8) | 0.982 (5.5) | 0.75 |
| 0.02 · t, 2.3 degrees of freedom | 0.969 (27) | 0.976 (27) | 0.980 (26) | 0.905 |
| shifted: N(−0.01, 0.02), mostly harmful | 0.811 (4.1) | 0.834 (2.4) | 0.843 (2.5) | 0.72 |
| spike: 70% exactly 0, 30% N(0, 0.05) | 0.776 (16) | 0.881 (13) | 0.913 (11) | 0.565 |

From 30 past experiments the share wrong is at most 0.05 within Monte Carlo error in the normal
and t worlds (gate cells; N(0, 0.02) at 30 measures 0.069 ± 0.010). Limits:

- **Fewer than 30 past experiments** describe the spread poorly: the fit can put nearly all its
  weight on the smallest scale. The engine still returns the posterior under that prior, but the
  prior itself is too narrow: an experiment far outside it is shrunk hard towards 0, and at 10
  past experiments 10–11% of the reports of 95% or more were wrong in the normal and t worlds.
- **Mostly harmful or mostly null changes** (the shifted and spike worlds): the prior is centred at
  0 and its reports stay right in only 0.78–0.91. No estimated centre held up under fat tails
  (derivation note, §5.5).
- **Pass every past experiment**, not only the shipped or significant ones, and leave out the one
  you are analysing. Rows of an experiment with several challengers are taken as independent.
- **A different kind of change** (pricing after years of layout tests) is a different world; the
  history does not describe it.
- **Monte Carlo:** under a `MixtureLiftPrior` the draws come from a mixture of normal
  approximations to the posterior, one per combination of the prior's scales, mixed with 10% of
  the plain Beta posteriors and reweighted to the exact posterior. The probabilities match exact
  quadrature within Monte Carlo error even when the data lie far outside the prior (calibration
  module `test_lift_prior_conflict`: 1,080 experiments, largest error 3.2 standard errors), and
  they do not depend on the order of the arms. The engine adds batches of `n_samples` draws while
  `prob_beat_control_mc_se` is above 0.005, up to ten times `n_samples`; `n_samples` in the result
  is the number used. With a fitted prior one batch is nearly always enough. A hand-built mixture
  of many scales with four or five arms can take 20 seconds and still carry
  `low_effective_sample_size`.

The derivation, the alternatives measured and the decisions are in the
[derivation note](dev/derivations/lift-prior-history.md).

Each probability comes with its Monte Carlo standard error (`prob_beat_control_mc_se`,
`prob_being_best_mc_se`); `mc_margin(se=...)` turns it into a margin, which covers the exact value
in 94–96% of runs at a nominal 95%. The older `mc_margin(p, ess)` with the Kish effective sample size
covers as little as 77% under a lift prior the data contradict, and is deprecated. The rates per
design are in the [calibration note](dev/design/calibration-gate.md), §10, and the method in the
[derivation note](dev/derivations/bayesian-priors.md).
