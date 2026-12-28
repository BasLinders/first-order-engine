# regression adjustment with several covariates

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
  the analysis. `missing="drop"` keeps the earlier behaviour of leaving those rows out. **This
  changes results for data with missing covariate values.**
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
