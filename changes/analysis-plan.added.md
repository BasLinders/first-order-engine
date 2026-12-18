# an analysis plan, written before the data, that `analyze()` checks itself against

`AnalysisPlan` records the choices of an experiment's analysis before the data arrive: the
primary metric (`primary_metric`), the variants with the control first and their
`expected_split`, the `method` with its `alpha` and `options`, the `sensitivity` methods and,
for `fixed`, `exact` and `bayesian`, the `planned_visitors` of all arms together. `mde`,
`power`, `experiment_id` and `notes` are recorded. An invalid plan raises when it is built.

- **The hash.** `plan.plan_hash()` (or `foe.analysis.plan_hash(plan)`) is the SHA-256 of the
  plan's canonical JSON, with defaults filled in, unset fields and the Bayesian `seed` left out.
  Record it where its date is on record (a ticket, a commit) before the data arrive. FOE cannot
  prove when a plan was written; your record can.
- **`analyze(..., plan=plan)`** takes the method, alpha, options, split and sensitivity methods
  from the plan unless you give them. `plan_hash=` raises if the plan is not the one you
  recorded, and `metric=` names the metric analysed (default: the plan's).
- **`AnalysisResult.plan_check`** lists every difference from the plan (`deviations`, each with
  `field`, `planned`, `used` and its flag) and says whether the call `follows_plan`. The hash is
  also in `analysis_settings.plan_hash`.
- **New diagnostic flags:** `metric_added_post_hoc`, `method_changed`, `alpha_changed`,
  `options_changed`, `arms_changed` and `stopped_before_plan` (fewer visitors than planned, for
  the fixed-horizon methods). More visitors than planned, and changed sensitivity methods, are
  listed without a flag.
- **Recommendation rule version "2".** With `stopped_before_plan`, a fixed or exact primary is
  `continue_collecting_data`: the test is valid only at the planned sample, as with a `look_id`.
  A Bayesian primary keeps its action and lists the flag in `caveats`. Without a plan every
  action is as before.

`analyze()`'s `method` now defaults to None, which means `fixed` without a plan. New public
names: `AnalysisPlan`, `PlanCheck`, `PlanDeviation`, `PlannedCheck` (in `foe.analysis` and
`foe.core.models`) and `foe.analysis.plan_hash`. The options models now live in
`foe.core.models.options`; import them from `foe.analysis` or `foe.core.models` as before.
