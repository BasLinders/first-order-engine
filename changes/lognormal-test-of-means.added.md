# a lognormal test of means for skewed revenue data

On the heuristic route of `ContinuousMetricEngine.run_comparison_suite`, non-normal data used to
get Welch's ANOVA. On heavy-tailed data with arms of different sizes or shapes that test rejects
far too often: on lognormal values with equal means at a nominal 5%, up to 29% per visitor and up
to 41% per transaction with 12-row arms, as the small arm's tail is mostly not in the sample.

Now, when the log values of every variant's positive values pass D'Agostino's normality test (at
least 8 positive values per variant; each variant at the Šidák level 1 − 0.95^(1/G), so that on
lognormal data the check rejects 5% of the time whatever the number of variants), the engine tests the means with the generalized variable of
Krishnamoorthy and Mathew (2003) for lognormal means, per visitor with the share of visitors who
buy: `test_name` "Lognormal test of means", `test_statistic_name` `"D2"`. It uses 100,000 draws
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
