# the Bayesian engine ties the arms together and reports its Monte Carlo error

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
