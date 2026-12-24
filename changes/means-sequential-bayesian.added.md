# sequential tests and a Bayesian model for means and ratio metrics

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
