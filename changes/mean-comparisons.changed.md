# each challenger's mean against the control's on every route that tests means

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
