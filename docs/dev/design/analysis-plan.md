# Pre-registered analysis plan (roadmap item C1.2)

Status: **implemented 2026-12-18**; decisions in §10. Settled during implementation:

- **Sensitivity methods in the plan are `PlannedCheck`s** (`method` and `options`, defaults
  filled in). The plan accepts names and options models as `analyze()` does, but an options
  dict alone does not name its method, so the stored form names it and the plan round-trips
  through JSON.
- **Where the code lives.** The options models moved from `analysis.py` to
  `foe/core/models/options.py`, so that `plan.py` can use them and `AnalysisResult` can hold a
  `PlanCheck`; they are still exported from the same packages. `FIXED_HORIZON` and
  `DEFAULT_ALPHA` moved to `methods.py`.
- **A call with another method than the plan's** gets that method's default options and, when
  either method is Bayesian, no alpha from the plan; only `method_changed` is raised for it, not
  `options_changed` or `alpha_changed`. The plan's sensitivity methods are kept when the new
  primary allows them.
- **Other variants than the plan's**, when the plan has an `expected_split`, need their own
  split: the call raises without one. Splits are compared as proportions, and equal weights
  given explicitly equal None.
- **Empty lists are left out of the canonical form** as well as None, so a list field added
  later keeps old hashes.
- **`metric=` and `plan_hash=` without a plan raise**: there is nothing to check them against.
- **`stopped_before_plan` stays in `caveats`**; the rationale's sentence on diagnostic flags
  that do not change the action leaves it out when it set the action (fixed, exact).
- **Tests**: `tests/test_analysis_plan.py`, 59 tests in about 25 s.

## 1. Goal

C1.1 made one method the primary and the others sensitivity checks, but FOE sees the method only
when it is asked to analyse: nothing shows that it was chosen before the data. The same holds for
every choice that moves a false-positive rate. Each one is harmless when made in advance and a
way to find effects that are not there when made after a look at the data. Null experiments,
normal approximation, 2,000,000 replicates, nominal two-sided 5%:

| Choice made after the data | False positives |
|---|---|
| None (the plan as written) | 5.0% |
| Test one-sided, in the direction the data show | 10.0% |
| Stop at half the planned sample if significant, else at the plan | 8.3% |
| Look at 25%, 50%, 75% and 100% of the plan, stop when significant | 12.6% |
| Not significant at the plan, so extend to 150% | 7.7% |
| Not significant at the plan, so extend week by week to 200% | 11.2% |
| Three challengers (Šidák: 4.5%), keep only the best and test it alone | 12.5% |

(Equal arms; the three challengers share one control. Simulated as a Brownian motion of the z
statistic.)

C1.2 adds an **analysis plan**: an object the caller writes before the data, with the choices
`analyze()` makes. FOE hashes it, so the caller can register the hash where its date is on record
(a ticket, a commit, an e-mail), and every analysis given the plan checks itself against it. A
deviation is not an error, as plans do change for good reasons. It is reported in the result, as
a structured list and as risk flags, so the reader of the result sees it.

FOE stays stateless (ground rule 8): the caller holds the plan and passes it in. FOE cannot prove
that the plan came before the data; the hash makes that provable by whoever holds the record.

C1.2 computes no new statistic and needs no derivation note. It changes one rule of A2's
recommendation (§7).

## 2. Today

- `analyze()` takes `method` (default `fixed`), `alpha`, `options` (one model per method),
  `expected_split`, `sensitivity`, `look_id` and `looks`, and echoes them in `analysis_settings`.
- It analyses one conversion metric and has no name for it. It takes no covariates (Lin's
  adjustment is outside `analyze()`), no estimand (every method reports the difference and the
  ratio), and no correction choice (each engine sets its own, Šidák for the fixed test).
- A2 gives the fixed and exact tests `continue_collecting_data` when a `look_id` marks repeated
  looks, because they are valid only once, at the planned sample (A2 decision 3). FOE does not
  know the planned sample, so an analysis on half the data with no `look_id` can say `ship`.
- A5 left `plan_hash` for this item (`analysis_settings`, settings-echo note §5).

## 3. What the plan holds

The roadmap lists metrics and roles, estimand, method, alpha, MDE, correction, looks, planned n
and covariates. A field FOE does not check gives the reader an assurance FOE cannot back, so the
plan holds what `analyze()` can check today, and the rest arrives as optional fields with the
items that make it checkable (decision 1):

| Field | Checked against | Today |
|---|---|---|
| `primary_metric` | `analyze(metric=...)` | ✓ |
| `variants`, `expected_split` | the call's variants and split | ✓ |
| `method`, `alpha`, `options` | the call's | ✓ |
| `sensitivity` | the call's | ✓ |
| `planned_visitors` | the visitors analysed (fixed-horizon methods) | ✓ |
| `mde`, `power` | recorded; `mde` must equal √τ for the mixture sequential test | recorded |
| `experiment_id`, `notes` | recorded | recorded |
| secondary metrics, guardrails, correction | the call's `secondary`, `guardrails`, `metrics`, `metric_correction` (B3) | ✓ |
| region of practical equivalence (`rope`) | the call's `rope` (B4): one that differs is refused, one the plan lacks is recorded | ✓ |
| covariates | when `analyze()` takes them (B5 / C3.1) | later |
| estimand | when there is more than one (C2, C5) | later |
| looks and state | A6 | later |

```text
AnalysisPlan
  experiment_id: str | None          the caller's identifier, hashed
  primary_metric: str                the one metric analyze() decides on
  variants: list[str]                control first
  expected_split: list[float] | None None: equal
  method: AnalysisMethod             the primary
  alpha: float | None                None: 0.05 (refused for bayesian, as in analyze())
  options: MethodOptions | None      the method's options model; None: its defaults
  sensitivity: list[PlannedCheck]    default empty; names or options models accepted
  planned_visitors: int | None       all arms together; required for fixed, exact, bayesian,
                                     refused for the sequential methods (their horizon is in
                                     options: max_visitors)
  mde: float | None                  absolute difference in rate; recorded
  power: float | None                recorded
  notes: str | None                  free text, hashed
```

The plan validates on its own: its options model must belong to its method, the sensitivity
methods follow C1.1's rules, `expected_split` has one weight per variant, and with the mixture
sequential test a given `mde` must satisfy τ = mde². An invalid plan raises when it is built.

## 4. The hash

`plan.plan_hash()` (also `foe.analysis.plan_hash(plan)`): SHA-256, 64 lowercase hex digits, of
the plan's canonical JSON: `model_dump(mode="json")` with None and empty lists left out and
`alpha` and the options filled in with their defaults, keys sorted, no whitespace, UTF-8
(decision 3).

- **Defaults filled in.** `options=None` and `options=FixedOptions()` are the same plan and get
  the same hash, as are `alpha=None` and `alpha=0.05`. A later FOE release that changes a
  default changes the hash, because the analysis the plan stands for changes.
- **None left out.** A field added to `AnalysisPlan` in a later minor release is optional with
  default None, so a plan written before it keeps its hash.
- **Labels and text included**, unlike `input_hash`: renaming a variant or the metric changes
  the plan.
- **`seed` left out** of `BayesianOptions` in the hash and the checks: with `seed=None` every
  call draws its own, and the Monte Carlo error at the default draws is far below any decision
  threshold.

The caller records the hash before the data. At analysis, `analyze(plan=..., plan_hash=...)`
raises when the plan's hash differs from the one given (decision 4), so a plan edited after
registration cannot pass silently. Without `plan_hash` the check is the caller's: the result
echoes the hash in `analysis_settings.plan_hash`.

## 5. API

```text
analyze(variants, visitors, conversions, plan=plan)            the plan supplies the choices
analyze(variants, visitors, conversions, plan=plan, alpha=0.1) an explicit argument wins and
                                                               is reported as a deviation
analyze(..., plan=plan, metric="conversion", plan_hash="3f…")

AnalysisResult
  ...
  plan_check: PlanCheck | None       None without a plan

PlanCheck
  plan: AnalysisPlan                 as given, so the result stands alone
  plan_hash: str                     also in analysis_settings.plan_hash
  deviations: list[PlanDeviation]    empty when the analysis follows the plan
  follows_plan: bool                 deviations is empty

PlanDeviation
  field: str                         "alpha", "options.alternative", "planned_visitors", ...
  planned: JSON value
  used: JSON value
  flag: RiskFlag | None              the flag it raises, None for a recorded difference
```

With a plan, `method`, `alpha`, `options`, `expected_split` and `sensitivity` default to the plan's
(decision 2). `method`'s default changes from `"fixed"` to None, which means `"fixed"` without a
plan, so calls without a plan are unchanged. `metric` defaults to the plan's `primary_metric`.

## 6. Checks and flags

Each check compares the call with the plan and adds a `PlanDeviation`; all flags are diagnostic
(decision 6):

| Deviation | Flag |
|---|---|
| `metric` is not `primary_metric` (after B3: not in any list of the plan) | `metric_added_post_hoc` |
| `method` differs | `method_changed` |
| `alpha` differs | `alpha_changed` |
| any option differs (alternative, priors, τ, cap, spending function, φ, draws) | `options_changed` |
| variants added, dropped, reordered (another control) or `expected_split` differs | `arms_changed` |
| fixed-horizon method, visitors of all arms together below `planned_visitors` | `stopped_before_plan` |
| visitors above `planned_visitors` | none: recorded (decision 7) |
| a sensitivity method added or dropped | none: recorded (decision 8) |

- **Coarse flags, detailed deviations** (decision 5). Six codes, five for the kinds of change
  and one for stopping early, and the list names each field. The roadmap's `covariates_changed`
  comes with covariates in `analyze()`.
- **Variant labels** are compared as a list. The SRM check then uses the call's split, and
  `arms_changed` says it differs from the plan's: a split edited after an SRM is exactly the
  change to see.
- **`stopped_before_plan`** applies to `fixed`, `exact` and `bayesian`. The sequential methods
  are built to stop early at a boundary and have no planned visitors of their own; a change to
  their cap or horizon is `options_changed`. The Bayesian rules are calibrated at a fixed sample
  (C1.3), so stopping it early moves their error rates as it does the tests'.
- **Above the plan.** One analysis on more data than planned is valid; the inflation in §1 comes
  from looking at the plan and going on. That is a repeated look, which `look_id` already marks
  (`fixed_horizon_peeking`).

## 7. The recommendation

A2 decision 3 gives the fixed and exact tests `continue_collecting_data` when a `look_id` marks a
look before the end, because the test is valid only at the planned sample. With a plan FOE knows
that sample, so `stopped_before_plan` on a fixed or exact primary gives every challenger
`continue_collecting_data` too, with the planned and analysed visitors in the rationale (decision
9). The Bayesian primary keeps its action and lists the flag in `caveats`, as it does with a
`look_id`. The other plan flags are diagnostic: listed in `caveats`, the action unchanged (A2
decision 8).

This changes a rule, so `rule_version` becomes "2". Results without a plan get the same action
as under "1".

## 8. Tests

No calibration module: C1.2 computes no statistic, and the table in §1 is the motivation, not a
claim of the code. Unit tests in `tests/test_analysis_plan.py`:

- The hash: stable across a JSON round trip, equal for `options=None` and the default options,
  unchanged by `seed`, changed by every other field; a fixed reference hash so an accidental
  change to the canonical form fails.
- Plan validation: options of another method, a sequential plan with `planned_visitors`, a
  fixed-horizon plan without it, τ ≠ mde², sensitivity rules.
- Each deviation and its flag, one at a time; no deviation and no flag when the call follows the
  plan; explicit arguments equal to the plan are not deviations.
- `plan_hash=` mismatch raises.
- A call without a plan is unchanged, field by field, against a 3.5.0 result.
- The recommendation: `stopped_before_plan` on fixed and exact gives
  `continue_collecting_data`; Bayesian keeps its action; `rule_version` "2".

## 9. Code, docs, versions

- `foe/core/models/plan.py`: `AnalysisPlan`, `PlanCheck`, `PlanDeviation`; exported from
  `foe.core.models` and `foe.analysis`, with schemas.
- `foe/analysis/plan.py`: the hash and the checks; `facade.py` takes `plan`, `plan_hash`,
  `metric`.
- `analysis_settings.plan_hash` (optional); `AnalysisResult.plan_check` (optional).
- Six flag codes in `RiskFlag` and `docs/risk-flags.md`; `recommend.py` rule and
  `rule_version`.
- A user page section on plans (where to record the hash, what is and is not checked).
- Release: additive, 3.6.0. Fragment `analysis-plan.added.md`.

## 10. Decisions

Each decision states what was chosen and why; the alternative follows.

1. **Only checkable fields.** The plan holds what `analyze()` can check today (§3); roles,
   guardrails, correction, covariates, estimand and looks arrive as optional fields with B3,
   B5/C3.1, C2/C5 and A6. A recorded field FOE ignores would look checked. `mde`, `power`,
   `experiment_id` and `notes` are recorded because a plan is also a record for people, and
   `mde` is checked where a method uses it (τ). Alternative: every roadmap field now, the
   unchecked ones marked as recorded only.
2. **The plan supplies the choices.** Without explicit arguments, `analyze(plan=...)` runs
   the plan, and every explicit argument that differs is a deviation. Following the plan is then
   the short call and deviating takes a visible argument. Alternative: the caller passes every
   argument and the plan only checks them.
3. **Hash of the canonical JSON with defaults filled in and None left out** (§4): equal plans
   get equal hashes and new optional fields keep old hashes. Alternative: hash the plan exactly
   as written (unset fields left out), so a changed FOE default keeps the hash.
4. **`plan_hash=` checks the registered hash and raises on a mismatch**: the plan changing
   after registration is the failure pre-registration exists to catch, and it is a wrong input,
   not a property of the data. Alternative: no argument; the caller compares
   `analysis_settings.plan_hash` with its record.
5. **Six coarse flags plus a deviation list** (`metric_added_post_hoc`, `method_changed`,
   `alpha_changed`, `options_changed`, `arms_changed` and `stopped_before_plan`): a program
   reads the kind from the flag and the details from the list. Alternative: one flag per field
   (`alternative_changed`, `tau_changed`, ...), or a single `deviates_from_plan`.
6. **All plan flags are diagnostic.** Gating means the data cannot support a conclusion
   (A1); a deviation changes how far to trust the analysis, not the data, and A2 would turn a
   gating flag into `investigate_data_quality`, the wrong action. Alternative: gating for
   `stopped_before_plan` and `arms_changed`.
7. **Visitors above the plan are recorded, not flagged** (§6): a single analysis on more data
   is valid, and repeated looks are `look_id`'s. Alternative: a flag `extended_beyond_plan`.
8. **Sensitivity methods added or dropped are recorded, not flagged**: they never change the
   primary (C1.1). Alternative: flag them with `options_changed`.
9. **`stopped_before_plan` on a fixed or exact primary gives `continue_collecting_data`**
   (§7), the same rule as a `look_id`, now that FOE knows the planned sample; `rule_version` "2".
   Alternative: diagnostic only, in `caveats`, `rule_version` unchanged.
