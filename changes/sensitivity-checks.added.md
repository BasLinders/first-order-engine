# sensitivity checks next to one primary analysis

`analyze(..., sensitivity=["bayesian"])` runs other methods on the same data next to the method
you chose, which stays the primary: its comparisons, `risk_flags` and `recommendation` are the
same with or without checks. Each check is a `SensitivityCheck` in `AnalysisResult.sensitivity`:
its `method`, its `comparisons` as its engine returns them, its own `analysis_settings`, and one
`Verdict` per challenger.

- **Which methods:** `fixed`, `exact` and `bayesian`, each once and not the primary, given as
  names or as options models (`BayesianOptions(seed=1)`). The sequential methods take no checks
  and cannot be one. The exact method keeps its visitor cap (`max_visitors_per_arm`, default
  1,000) and raises above it.
- **Verdicts at one level:** a verdict is `benefit`, `harm`, `none` or `untestable`
  (`insufficient_variance`), judged at the primary's one-sided error per comparison: alpha per
  comparison / 2 for a two-sided fixed or exact primary, 1 − 0.95^(1/k) for the Bayesian one.
  At their own levels the methods differ often by design (a two-sided 5% test against a 95%
  probability rule); at one level they differ in about 0.1–5% of experiments. Each verdict shows
  the primary's verdict next to it and its evidence, with the path of the field it comes from.
- **`methods_disagree`**, a new diagnostic flag, is added to `risk_flags` when a verdict differs
  from the primary's. The conclusion then depends on the method. Report the primary and say so;
  do not switch to the method that agrees with you. It does not change the recommendation, which
  lists it under `caveats`.
- A check's own flags stay on its comparisons. The SRM check still runs once on every call and
  gates the checks as well.

New optional field `analysis_settings.sensitivity_methods`. New public names: `SensitivityCheck`,
`Verdict`, `VerdictKind` (in `foe.analysis` and `foe.core.models`).
