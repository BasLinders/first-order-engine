# revenue per visitor as the primary of `analyze()`

`analyze(values=[...])` decides on a mean per visitor instead of the conversion rate. Give one
`ArmValues` (or dict) per variant with the sum and the sum of squares of the visitors' totals and,
for the lognormal test, four sums of logs; `conversions` is then the number of visitors with a
positive total. The SRM check, recommendation, sensitivity checks, ROPE, secondaries, guardrails and
plan work as for a conversion primary.

- Methods: `fixed` (`MeanTestResult`: the lognormal test of means when every variant looks lognormal,
  Welch's test otherwise) and `bayesian`. `route` in `FixedOptions` and `BayesianOptions` fixes the
  test in advance. The other methods, `exposure` and `dilution` refuse a mean.
- New fields, all `null` for a conversion primary: `AnalysisResult.metric_kind`,
  `ArmSummary.total` and `ArmSummary.mean`. `ArmSummary.rate` stays the share of buyers; read the
  effect from `comparisons`.
- `AnalysisPlan.metric_kind="mean"` plans such a test. A call with data of the other kind is refused,
  and so is one without the sums of logs when the plan leaves the test to the lognormality check.
  Existing plans keep their hash.
