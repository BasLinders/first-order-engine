# a region of practical equivalence (ROPE) for the primary and the secondary metrics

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
