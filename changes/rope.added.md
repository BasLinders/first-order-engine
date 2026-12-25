# a region of practical equivalence, and posterior intervals in Bayesian results

`analyze(..., rope={"low": -0.02, "high": 0.02})` sets the primary metric's region of practical
equivalence (ROPE): the effects too small to matter, on the relative lift (the default) or, with
`"scale": "difference"`, on the difference in rates. `AnalysisResult.rope` gives each challenger
its interval and a status:

- `above_rope`: the interval lies above the ROPE, so the effect is larger than any negligible one;
- `below_rope`: the interval lies below it;
- `inside`: the whole interval lies within it, so the challenger is practically equivalent to the
  control (equivalence by two one-sided tests at the interval's level);
- `inconclusive`: not decided at this sample. Expect this for most tests: `inside` on a ±2%
  relative ROPE at a 3% conversion rate takes about a million visitors an arm.

The interval is the comparison's own: the score interval for `fixed`, the exact interval for
`exact`, the always-valid interval at the last look for `sequential` (on the difference only, as it
has no relative interval), the repeated interval for `group_sequential`, and the equal-tailed
posterior interval for `bayesian`. A ROPE is set before the data: `AnalysisPlan` gains `rope`, a
call's ROPE that differs from the plan's is refused, and one the plan lacks is recorded in
`plan_check`. `AnalysisSettings.rope` echoes it. A secondary metric takes its own ROPE as
`MetricSpec(..., rope=(low, high))`, in the metric's direction, and reports `rope_status`.

`BayesianResult` gains `ci_relative` and `ci_diff`, equal-tailed posterior intervals of the lift
and the difference at `credible_level`, 0.95^(1/k) for k challengers (the weighted quantiles of the
draws), for conversions and for means. A Bayesian result can therefore now serve as a guardrail.

A ROPE does not correct the winner's curse: a significant estimate is still biased upward.
