# secondary and guardrail metrics, with corrections across metrics

`analyze()` takes the results of other metrics of the same experiment next to the primary:

- `secondary={"name": result, ...}` reports each secondary metric as a `SecondaryMetric` in
  `AnalysisResult.secondary`: one `MetricEffect` per challenger (estimate, interval, its one-sided
  level `alpha_side`, p-value), and the p-values adjusted over every (metric, challenger) pair as
  one family. `metric_correction` picks the correction: `"holm"` (the default; familywise error
  under any dependence), `"benjamini_hochberg"` (false discovery rate for independent or positively
  dependent metrics), `"benjamini_yekutieli"` (false discovery rate under any dependence),
  `"e_bh"` (for mixture sequential results: Benjamini-Hochberg on 1/e, valid under any dependence
  and at any stop) or `"none"`. `significant` is the adjusted value at most the primary's alpha.
  A Bayesian result is reported untested (no adjusted value).
- `metric_gate` sets how the secondaries depend on the primary. With `"serial"`, the default, the
  secondary family is tested only when the primary rejects for every challenger; otherwise every
  secondary keeps its adjusted p-values but none is significant, and `SecondaryMetric.gated` is
  true. The familywise error over the primary and the secondaries then stays at alpha, with no
  further correction. With `"none"` the secondaries are tested whatever the primary shows. A
  Bayesian primary has no test, so its default is `"none"`, and `"serial"` is refused with it.
  Guardrails and ROPE statuses are never gated.
- `guardrails={"name": result, ...}` judges each guardrail by its interval against a margin m:
  `non_inferior` when the interval's lower end lies above −m, `regressed` when its upper end
  lies below −m, otherwise `inconclusive`, with `harm_shown` when the upper end lies below 0. A
  `GuardrailMetric` per guardrail lands in `AnalysisResult.guardrails`. Guardrails are not
  corrected among themselves: each must hold on its own, so a correction would only loosen the
  rule.
- `metrics=[MetricSpec(...)]` gives each metric its role (`secondary` or `guardrail`), its
  direction (`higher_is_better`, the default, or `lower_is_better`: refunds, bounces, latency;
  the effect is then turned around so that a positive value is good), the scale of its effect
  (`relative`, the default, or `difference`) and a guardrail's `margin`, required for a
  guardrail.

A result can be any engine's: `analyze()`'s own `AnalysisResult`, a list of fixed, exact,
sequential or group-sequential comparisons, a `ContinuousMetricResult` run with a `control_label`
(each challenger's own p-value and intervals, on every route that tests means), or a list of `MetricEffect` built by hand. A result analysed at a higher alpha than
the primary, a one-sided secondary, a relative effect on a mean whose control is not positive, and a
guardrail without an interval or from a Bayesian result are refused.

`AnalysisPlan` gains `metrics`, `metric_correction` and `metric_gate`, so the roles, directions, margins and
correction are fixed before the data come in. A metric analysed but not in the plan is recorded as
a deviation with `metric_added_post_hoc`; a spec or correction that differs from the plan's is
refused. Plans without these fields keep their hash.

`foe.stats.multiple_testing` gains `holm`, `benjamini_yekutieli` and `e_bh` next to
`benjamini_hochberg`, and `Correction` gains `holm`, `benjamini_yekutieli` and `e_bh`.
`AnalysisSettings` echoes `metric_correction`, `metric_gate` and `guardrail_alpha`. A new diagnostic flag,
`guardrail_inconclusive`, marks a result with an inconclusive guardrail.
