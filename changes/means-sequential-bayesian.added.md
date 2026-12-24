# sequential tests of means and ratio metrics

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

`analyze()` still analyses one conversion metric.
