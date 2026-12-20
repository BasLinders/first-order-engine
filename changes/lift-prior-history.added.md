# a lift prior estimated from past experiments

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
- Under a `MixtureLiftPrior` the engine adds draws until `prob_beat_control_mc_se` is at most
  0.005, up to ten times `n_samples`. The result's `n_samples` is the number of draws used, and
  calls can take longer. Nothing changes for calls with a normal `LiftPrior` or none.
- `LiftPriorSettings` (the settings echo and `BayesianOptions.lift_prior`) gains optional
  `scales` and `weights`. For a mixture, `mean_log_lift` is 0 and `std_log_lift` is the
  mixture's standard deviation. New schema `MixtureLiftPrior.json`.
- New diagnostic flag `low_effective_sample_size` on `BayesianResult` and the rows of
  `run_monetary_projection`, for every lift prior. It is set when fewer than 1,000 effective draws
  carry the weight: the data lie far outside the prior, and the probabilities and their standard
  errors cannot be trusted as the posterior under it. A narrow `LiftPrior` given by hand can now
  raise it too.
- New names in `foe.bayesian`: `estimate_lift_prior`, `MixtureLiftPrior`, `MIXTURE_SCALES`,
  `MIN_PAST_EXPERIMENTS`.
