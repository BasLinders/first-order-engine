# Structured risk flags (roadmap item A1)

Status: **implemented.** The maintainer signed off on 2026-12-12 with the recommendation for each
decision in §9. The user-facing reference is [Risk flags](../../risk-flags.md).

## 1. Goal

Today FOE reports problems with a result only as free text: `warning` on `FrequentistResult`,
`warnings` on `ContinuousMetricResult`, `fit_warnings` from the interaction engine, and nothing at
all for some conditions a caller should know about (an SRM, an inferred control, an undefined
relative interval). A program, or an agent, can only find these by parsing English.

A1 adds a fixed vocabulary of machine-readable codes, `RiskFlag`, and a `risk_flags` list on every
experiment result. The text stays, unchanged, for people. Later items build on the codes: A2's
recommendation is forced to `investigate_data_quality` by any gating flag, A3 publishes them in
the schemas, and A4 collects them in one `AnalysisResult`.

## 2. Design

**Type.** One string enum, `foe.core.models.RiskFlag(str, Enum)`. Each member's value is its code,
a stable snake_case string, so a flag serializes to JSON as that string and compares equal to it.

**Severity.** Each code has exactly one fixed severity, never decided at run time:

- **gating:** the data cannot support any conclusion until the problem is explained (A2 forces
  `investigate_data_quality`);
- **diagnostic:** the result stands, but its reading changes (a different estimand, a less
  reliable approximation, a missing part).

Exposed as `RiskFlag.is_gating` (a property) and `foe.core.models.GATING_FLAGS` (a frozenset), so
callers need no table of their own.

**Field.** `risk_flags: List[RiskFlag] = []` on every result in §6:

- always present, empty when nothing applies;
- no duplicates, in enum declaration order, so equal results give equal lists and equal JSON;
- in dict results, a `"risk_flags"` key with a list of code strings.

**What a flag carries.** A code only, no detail. Detail (which variant, which value) stays in the
existing text and fields. See §9, question 1.

**Output forms (rule 9).** JSON: a list of strings, which validates back into the model. NumPy:
flags are labels, not numbers, so the NumPy form keeps them as a list of `str`. A4 decides how
they sit next to the arrays in `AnalysisResult`.

**Stability.** Codes and severities follow rule 10: they change only in a major version. A new code
is a minor version. A code enters the enum only together with the detector that sets it, so the
enum never promises a check FOE does not make (§5).

**Documentation.** A user-facing page, `docs/risk-flags.md`, with one row per code: severity, which
results set it, the trigger, and what the caller should do. A test checks that every enum member is
on the page, and that the page lists nothing else.

## 3. Flags defined in A1

| Code | Severity | Set on | Trigger | Text today |
|---|---|---|---|---|
| `srm_detected` | gating | `SRMEngine.calculate_chi_squared` | `is_mismatch` (χ² goodness-of-fit p < alpha, default 0.01) | none (the `conclusion` only) |
| `segment_srm_detected` | diagnostic | rows of `SRMEngine.diagnose_segments` | that segment's `is_mismatch` | none |
| `insufficient_variance` | diagnostic | `FrequentistResult` | the degenerate fallback: unpooled SE is 0 (both arms at 0% or 100%) | `warning`, "Both arms converted at 0% or 100%…" |
| `sparse_conversions` | diagnostic | `FrequentistResult` | an arm with fewer than 5 conversions or 5 non-conversions (§9, question 2) | none |
| `relative_interval_undefined` | diagnostic | `FrequentistResult`, `BoschlooResult`, Lin dicts | `uplift` is not None but `ci_relative` is None (challenger at 0 conversions) | none |
| `relative_interval_unbounded` | diagnostic | same | `ci_relative` is (-inf, inf) | none |
| `control_inferred` | diagnostic | Lin dicts | `control_label` omitted, so the alphabetically first label was used | none (docstring only) |
| `high_false_positive_risk` | diagnostic | `DecisionRiskResult` | `fpr_at_p` > 0.20, the threshold at which `generate_conclusion_statement` already words a win as provisional when given a risk | none |
| `primary_test_failed` | diagnostic | `ContinuousMetricResult` | the global test could not be computed and was treated as non-significant (Gamma means test, Negative Binomial fit) | `warnings` |
| `secondary_test_failed` | diagnostic | `ContinuousMetricResult` | the distribution test, the two-part spend test or a post-hoc could not be computed | `warnings` |
| `rank_test_fallback` | diagnostic | `ContinuousMetricResult` | a rank test replaced the test of means (too few rows to test normality, or Welch's ANOVA failed): the result compares typical values, not means | `warnings` |
| `poor_distribution_fit` | diagnostic | `ContinuousMetricResult` | Gamma route: a variant's Kolmogorov-Smirnov p < 0.05 | `warnings` |
| `posthoc_not_run` | diagnostic | `ContinuousMetricResult` | global test significant with 3+ groups but no `control_label` | `warnings` |
| `separation` | diagnostic | interaction term dicts | a variant combination at 0% or 100%, or fitted probabilities on the boundary | `fit_warnings` |
| `not_converged` | diagnostic | interaction term dicts | IRLS stopped at the iteration cap | `fit_warnings` |
| `term_not_estimable` | diagnostic | interaction term dicts (that term only) | the term is aliased (no data for its combination) | `fit_warnings` |
| `continuity_correction_applied` | diagnostic | pairwise-screen term dicts | the 0.5 correction was added for that pair | `warnings` of the screen |

Model-level conditions of the interaction fit (`separation`, `not_converged`) are repeated on
every term dict, because the engine returns a list of term dicts and adding a top-level key would
change its return shape.

## 4. Text that stays text only

These notices describe what was done, not a risk to the conclusion, so they get no code:

- "Per-transaction analysis excluded N zero-value rows." (by definition of the per-transaction unit)
- "No zero-value rows found; per-visitor and per-transaction analysis are equivalent."
- "N% of the rows are zero, so the rank test is not reported as the distribution test." (the
  two-part breakdown is reported instead, in `two_part`)
- The `DeprecationWarning` of `run_monetary_projection(prob_best_overall=...)` (a Python warning
  about the call, not about the data).

## 5. Roadmap codes not defined in A1

Each enters the enum with the item that builds its detector.

| Code | Severity | Comes with |
|---|---|---|
| `duplicate_units`, `cross_arm_units`, `blank_unit_ids`, `blank_outcome_imbalance` | gating | A8 |
| `state_mismatch` | gating | A6 |
| `stratum_srm_detected` | gating | stratified designs (Part C) |
| `covariate_imbalance`, `covariate_leakage_suspected` | gating | A7 / C3 |
| `fixed_horizon_peeking` | diagnostic | A5 (`look_id`) |
| `stale_sequential_tau`, `bayesian_repeated_looks` | diagnostic | A6 |
| `no_cross_fitting` | diagnostic | first ML estimator |
| `heavy_tailed_revenue`, `methods_disagree`, `prior_sensitive`, `subgroup_interaction_detected` | diagnostic | the items that define their tests |

The roadmap's "negative binomial dispersion gate" flag is not defined: see §9, question 4.

## 6. Which results get `risk_flags`

| Result | How |
|---|---|
| `FrequentistResult`, `BoschlooResult`, `BayesianResult`, `ContinuousMetricResult`, `DecisionRiskResult` | model field |
| `run_lin_adjustment` per-variant dicts | `"risk_flags"` key |
| `SRMEngine.calculate_chi_squared` dict, `diagnose_segments` rows | `"risk_flags"` key |
| `InteractionEngine.run_interaction_analysis`, `screen_pairwise_interactions` term dicts | `"risk_flags"` key |

Not in A1:

- the sequential trajectory DataFrame (A4 turns it into a model, which gets the field then);
- pretest and power planning, the viz engine, data extraction: these are not inference results;
- forecasting (§9, question 3).

`BayesianResult` gets the field, empty for now: its first codes (`prior_sensitive`,
`bayesian_repeated_looks`) come with later items.

## 7. Compatibility

Additive. Every existing field and text keeps its value; results gain one field or key. Results
validated from JSON written before A1 still load (the field defaults to empty). A minor release.

## 8. Tests

- One test per code: an input that triggers it, and a close input that does not.
- Every result in §6 has the field or key, also when it is empty.
- Each `warning` / `warnings` / `fit_warnings` text in §3 comes with its code, and each text in §4
  comes with no code.
- JSON round trip of each model with flags set; dict results contain plain strings.
- The docs page lists exactly the enum's members; `GATING_FLAGS` matches the severities.

## 9. Decisions for the maintainer

1. **Codes only, or codes with detail?** Recommended: codes only, as the roadmap says. Detail
   stays in the text and fields, and `list[RiskFlag]` is the simplest stable contract. The
   alternative is a list of objects (`code`, `severity`, `subject`, `detail`). That is richer for
   agents, but every detail becomes part of the contract.
2. **`sparse_conversions` threshold.** Recommended: fewer than 5 conversions or 5 non-conversions in
   either arm, the usual large-sample rule of thumb, reviewed against the calibration grid in
   C1.3. A source-backed threshold would need the C1.3 results first.
3. **Forecasting.** Recommended: out of A1. It is not an experiment result, and its two notices
   (short history for yearly seasonality, holidays on weekly or monthly data) would add codes
   outside the experiment contract. The roadmap says "every result"; narrowing that to every
   inference result is the change.
4. **The negative binomial dispersion gate.** The count gate routes a count KPI to the Negative
   Binomial model, and `test_name` and `dispersion_alpha` already show it. Recommended: no flag,
   because the route is not a risk. If the intent was a flag for overdispersion that a Poisson or
   normal model would miss, it needs its own definition first.
5. **Segment SRM severity.** `diagnose_segments` tests every segment at alpha without a
   multiplicity correction, so some segments fail by chance. Recommended: `segment_srm_detected`
   as diagnostic, and the gating `stratum_srm_detected` kept for stratified designs.
