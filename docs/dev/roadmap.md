# Roadmap

The plan of record for FOE's methods and result contract. **Every PR updates this document:** set
the status of the items it touches and add a row to the [progress log](#progress-log).

It replaces the methods gap analysis of November 2026. Every item from that analysis now sits in
Parts A–C below, marked ✱.

Status: ☐ open · ◐ in progress · ☑ done.

## 1. Goal and context

**Goal.** FOE aims to be the best-in-class inference engine for A/B/n testing, causal inference
and hypothesis testing, ML-based methods included. "Best in class" means trustworthy first: every
number is calibrated, validated against an independent implementation, comes with diagnostics that
gate the conclusion, and is honest about its uncertainty. FOE competes on integration and rigour,
not on implementing every estimator in existence.

**Context.** FOE is a pure Python library (Pydantic models, NumPy). The only I/O is the opt-in
`foe.data` (BigQuery/GA4), which no stats engine imports. The downstream consumer pins FOE to a
commit.

Two kinds of gap motivate this plan:

- **The result contract.** Results are Pydantic lists, pandas DataFrames or dicts, and the verdict
  is prose (`conclusion: str`). An automated caller has nothing structured to act on (Part A).
- **Missing methods**, for experiments (Part B), for causal inference beyond the randomized
  A/B test (Part C), and for hypothesis tests on samples outside an experiment (C8).

**Plans this one respects.**

- [Dependency reduction](dependency-reduction.md): no new core runtime dependencies; native NumPy
  code.
- [Module split](module-split.md): module layout; `tests/test_module_size.py` keeps passing.
- `tests/test_dependency_boundary.py` keeps passing.
- `r_validation/`: an independent check for everything new (rule 4).

## 2. Ground rules

These apply to every item.

1. **Clean room.** No code, docstrings, docs, tests, fixtures or example data from any other
   library. Implement from the primary papers. Other libraries serve only as feature lists and as
   validation oracles.
2. **Neutral references.** No other tools named in code, docstrings, docs or the changelog. Cite
   the literature. Oracle packages are named only in `r_validation/`.
3. **Derivation note first** in `docs/dev/derivations/`, reviewed by the maintainer against its
   sources before implementation starts. Sources are checked at one of two tiers:
   - **Tier 1: primary source.** The note is checked against the original paper. Required whenever
     a free copy exists (arXiv, working paper, open journal, the author's page, or free reading
     through a library or the publisher).
   - **Tier 2: open secondary sources.** When the original is paywalled, the note is checked
     against at least two independent open sources that state the formula (open textbooks, open
     reviews, later papers that restate it). The original is still cited for attribution, marked
     "checked via open sources; equation numbers not verified". If the sources disagree with each
     other or with the oracle, the item waits for the original or is dropped.

   AI-generated summaries can point to sources but never count as one. Tier 2 does not relax
   rules 4 and 5: the oracle and calibration checks apply in full.
4. **Independent oracle required**, plus hand-computed cases. Disagreements are investigated and
   documented, never resolved by loosening a tolerance.
5. **Calibration gate**: false-positive rate and coverage for every estimator (C1.3).
6. **Small PRs**: one estimator or one contract item per PR.
7. **No new core dependencies.** ML is pluggable; an optional `foe[ml]` extra is boundary-tested.
   `hypothesis` is allowed for tests.
8. **Stateless**: state across looks is a caller-held object, passed in and returned.
9. **Two output forms**: JSON for cloud callers and NumPy arrays for Python callers, from one model.
10. **Result contract** (Part A) on every result.

**Workflow.** One branch per PR, named for the work (e.g. `contract/risk-flags`). The maintainer
commits and pushes; the PR title and body come with the change.

- **Conventional titles.** PR titles read `<type>(<scope>): <summary>`, e.g.
  `feat(contract): settings echo and input hash (A5)`, `fix(frequentist): …`,
  `docs(dev): …`. Types: `feat`, `fix`, `perf`, `revert`, `docs`, `refactor`, `test`, `ci`,
  `build`, `chore`, `style`; a `!` before the colon marks a breaking change. CI checks the title.
- **Changelog fragments.** A PR with a change users can see adds one file to `changes/`; the
  release script assembles them into `CHANGELOG.md` (see `changes/README.md`).
  CI checks that the fragment exists, except for title types that need none.
- **Prose follows the numbers.** A conclusion text claims nothing its fields do not support, and
  a reported probability is held to calibration like any other number (C1.7).

## 3. Architecture

- **New subpackage `foe/causal/`** with `design/` (diagnostics), `estimators/`, `hte/` and
  `sensitivity/`. Experimental extensions stay in their existing engines.
- **Stateless, two output forms.** See rules 8 and 9.
- **Pluggable ML.**
  - Nuisance models (double ML, AIPW, meta-learners, CUPAC) accept any object with `fit(X, y)` and
    `predict(X)` / `predict_proba(X)`.
  - Native NumPy defaults: ridge, logistic, and a simple gradient-boosting option.
  - Native causal forests live in the core.
  - `foe[ml]` optionally wraps third-party learners. The dependency-boundary test ensures the core
    never imports it.
- **Cross-fitting by default** for every ML-based estimator: K seeded folds, echoed in
  `analysis_settings`. Disabling it is explicit and adds `no_cross_fitting`.
- **Estimand first.** The caller states the estimand (ATE, ATT, LATE, CATE, …). FOE raises or flags
  when the design cannot identify it.

## 4. Part A — Result contract

### A1. Structured risk flags ☑

Done: [design note](design/risk-flags.md) and user-facing [reference](../risk-flags.md). The note
narrows the codes below to those with a check today; the rest enter with their items. Forecasting
results are out of scope (not inference results), and the negative binomial route gets no flag.

- A `RiskFlag` str-enum and a `risk_flags: list[RiskFlag]` field, always present on every result.
- **Gating flags:** `srm_detected`, `stratum_srm_detected`, `duplicate_units`, `cross_arm_units`,
  `covariate_imbalance`, `covariate_leakage_suspected`, `blank_outcome_imbalance`,
  `state_mismatch`, plus the gating flags from Part C.
- **Diagnostic flags:** `sparse_conversions`, `heavy_tailed_revenue`, `fixed_horizon_peeking`,
  `control_inferred`, `insufficient_variance`, `subgroup_interaction_detected`,
  `methods_disagree`, `prior_sensitive`.
- The existing free-text `warning` / `warnings` map onto flags; the text stays for humans.
- Diagnostic flags for a missing or unbounded relative-lift interval (`ci_relative` None or
  (-inf, inf), from C1.5).
- FOE's own strengths become flags too: a high false-positive risk at the observed p; the negative
  binomial dispersion gate.

### A2. Machine-readable recommendation, opt-in ☑

Done: [design note](design/recommendation.md) (decisions in §10). `analyze(recommend=True)` and
`foe.analysis.recommend(result)`; calibration modules `test_recommendation`, `test_recommendation_sequential` and `test_recommendation_group_sequential`. Always-valid and
repeated p-values joined the evidence with C1.17.

- `recommendation: None | Recommendation`, default `None`.
- `action` ∈ {`ship_<variant>`, `continue_collecting_data`, `do_not_ship`, `stop_and_rollback`,
  `investigate_data_quality`}.
- `rationale`, and `evidence` with a `kind` (`p_value`, `always_valid_p_value`,
  `repeated_p_value`, `probability_beats_control`, `relative_ci_low`, `rule`) and a `value`.
- Any gating flag forces `investigate_data_quality`, or the matching causal gate.

### A3. Schemas and versioning ☑

Done: [design note](design/schemas.md) and user-facing [Stability and JSON](../stability.md). The
dict results had `TypedDict` schemas until A4a turned them into models.

- A JSON schema for every input, output, state and plan model, exported from one place (e.g.
  `foe.schemas.all_schemas()`).
- `schema_version: "1"` on every top-level result.
- An explicit JSON encoding for infinite and missing values: today infinite interval bounds
  serialize as `null` and do not validate back into the model (one-sided `ci_diff`, unbounded
  `ci_relative`).
- `docs/stability.md`: field names and flag codes change only in a major version.

### A4. One `analyze()` facade for experiments ☑

[Design note](design/analyze-facade.md), accepted 2026-12-13. Two PRs: **A4a** (☑, breaking, 3.0.0)
turns the row results and the sequential and group-sequential DataFrames into models; **A4b** (☑,
additive, 3.4.0) adds `analyze()` (`from foe import analyze`) with one options model per method
(note §4, decisions 8–13).

- Runs SRM, then the chosen method (fixed / sequential / group-sequential / Bayesian), then
  guardrails and secondary metrics.
- Returns one `AnalysisResult`: `srm`, `comparisons`, `bayesian_arms`, `guardrails`,
  `risk_flags`, `recommendation`, `analysis_settings`, available as JSON and as NumPy arrays.
- The sequential and group-sequential DataFrame outputs become models.
- Phase C adds a parallel `estimate()` facade for observational designs, on the same contract.
- 3.0.0 also drops Python 3.10 (end of life), with a CI job on the downstream consumer's pinned
  versions in its place ([A4 note §6](design/analyze-facade.md)).

### A5. Settings echo ☑

Done: [design note](design/settings-echo.md) and the user-facing section in
[Stability and JSON](../stability.md#analysis_settings). τ, folds, ROPE, margin, estimand and the plan
hash are added with the items that give them a value.

- `analysis_settings` returns alpha, correction, priors, τ, seed, folds, ROPE, margin, estimand and
  plan hash.
- A deterministic `input_hash` (sha256 of the canonical payload, labels excluded) and an optional
  `look_id`.
- `look_id` with the fixed method adds `fixed_horizon_peeking`.

### A6. State across looks (sequential, group-sequential, Bayesian) ☐

- A serializable state object that the caller holds, passes in and receives back updated. FOE
  writes no files.
- Checks: cumulative counts never decrease; settings never change.
- τ stays pinned; a crossed threshold stays crossed (running maximum of the e-value); always-valid
  and repeated intervals are intersected across looks.
- Flags `stale_sequential_tau` and `bayesian_repeated_looks`.
- A mismatch raises unless `force=True`, which adds `state_mismatch`.

### A7. Dry run and A/A checks ◐

Design note, with A8: [design/aa-checks.md](design/aa-checks.md), decisions in §9.

- `validate_only=True` ☑: check inputs, plan and SRM and show no outcome. The analysis runs inside it,
  so that it refuses exactly what the analysis refuses.
- `aa_check()` on a live A/A test (two identical variants run by the testing tool) and on pre-period
  data: SRM, unit integrity, balance, null preservation.
- Optional resampling over N random reassignments to estimate the empirical false-positive rate
  (Wilson CI, exact binomial test).

### A8. Unit-level integrity on row-level input ☑

Designed with A7: [design/aa-checks.md](design/aa-checks.md). `check_units()` ☑; the check from counts
per combination of variants, with the GA4 query ☑. Neither check depends on the source of the data,
so that other analytics tools and warehouses can be added.

- A unit-id column raises `duplicate_units`, `cross_arm_units` and `blank_unit_ids`.
- A 2×K chi-square on blank-outcome rates across arms raises `blank_outcome_imbalance`.
- The binomial extraction keeps each user's first exposure, so a user who saw two variants is
  invisible in its counts: the extraction reports how many there were.

### A9. Agent skill ☐

`skills/foe/SKILL.md` plus `references/*.md`, loaded on demand: the workflow (data-quality gates
first), choosing a method and estimand, reading flags and evidence kinds, sharp edges. Written last
and updated after each phase.

### A10. Validation page ☐

`docs/validation.md`, generated from the calibration suite (C1.3): false-positive rate and coverage
per method, including a fixed-horizon test checked at every look, and the reliability of reported
Bayesian probabilities (C1.7).

### A11. Typed inputs and outputs for the remaining engines ☐

From [issue #46](https://github.com/BasLinders/first-order-engine/issues/46) ("Make FOE
API-ready"). A4a made the trajectories and the five dict results models, and `analyze()` takes the
looks of a conversion experiment as `SequentialDataPoint` records. What remains takes a DataFrame
with column rules no signature states, or returns a dict, a tuple or raw arrays with no schema:

- **(a) Pre-test results:** every `PretestEngine` planner (sample size, MDE tables, power; binomial,
  continuous and revenue per visitor; the tail and forecast variants) returns a model.
- **(b) SRM and frequentist helpers:** `SRMEngine.get_srm_thresholds`;
  `FrequentistEngine.assess_decision_risk` and `assess_result_risk` (onto the existing
  `DecisionRiskResult`), `estimate_monetary_impact` and `estimate_monetary_impact_per_variant`;
  the continuous engine's `run_business_case`, `estimate_monetary_impact_per_variant` and
  `gamma_goodness_of_fit`.
- **(c) Input models for interaction and behavioral data:** cell counts per variant combination
  for `InteractionEngine` (today implicit `visitors` and `conversions` columns), one result model
  in place of the `(results, warnings)` tuple; `BehavioralEngine.run_welch_inference` with a
  validated input and a result model in place of the dict with an `"error"` key, and no hard-coded
  variant column.
- **(d) Typed looks on the sequential engines:** `process_test_trajectory` and
  `process_mean_trajectory` of both engines accept records (`SequentialDataPoint`, and a records
  form for means), the DataFrame kept as a convenience.
- **(e) Bayesian projections and charts:** `run_monetary_projection` and
  `simulate_uplift_distributions` return models (draws as arrays through `to_arrays()`, rule 9);
  the `VizEngine` payloads get models, and its DataFrame inputs records.
- **Out of scope:** `DataEngine`, which keeps credentials and sessions and returns DataFrames; it
  belongs to the pipeline, not a stateless API.
- **Compatibility:** a changed return type is breaking. Either each part waits for the next major
  release, or the typed form ships as a new method next to the old one, which is deprecated
  (`deprecated` fragment) and removed in that release. Decided per part in a short design note,
  with (a) and (b) first, as the most-used.

### A12. A continuous primary in `analyze()` ☑

Design note: [design/continuous-primary.md](design/continuous-primary.md), in three work packages:
(1) the fixed test from sums ☑, (2) `analyze(values=...)` for fixed and Bayesian ☑, (3) the
sequential methods ☑.

`analyze()` takes conversions only as its primary, so a revenue primary bypasses the plan, the
sensitivity checks, the ROPE and the recommendation. The engines exist (B1, B2, C1.21).

- Design note first: `ArmSummary` requires `conversions` and `rate`, and the recommendation reads
  `rate` for direction and order; the fields stay valid for existing callers (`docs/stability.md`).
- The plan names the test: the heuristic route chooses its test from the data, a plan fixes it.
- Revenue per visitor first, in the methods that have a test of means (fixed, sequential,
  group-sequential, Bayesian). A ratio primary (AOV) later: its denominator is the buyers, so the
  SRM check needs every assigned visitor.
- Not part of A11, which changes no statistics.

### A13. Other analytics tools and warehouses ☐

- The extraction (`foe/data`) reads GA4 exports in BigQuery only. Other analytics tools and warehouse
  structures are to follow.
- Statistics and checks take rows under the caller's column names, or counts in a neutral form, and
  never names of a source. A new source is then a set of queries with the existing results.
- Not scheduled; design note first. New extraction work until then (A8) follows the second point.

## 5. Part B — Statistical methods

### B1 ✱. Ratio metrics with the delta method ☑

- AOV, revenue per session, CTR; from row-level data or the six sufficient sums per arm.
- The same SE doubles as the cluster-robust SE.
- Today `AnalysisUnit.PER_TRANSACTION` treats orders as independent, so its SEs are too small.
- [Derivation note](derivations/ratio-metrics.md), decisions in §10: a `unit_col` on `ContinuousMetricConfig` and a function on the six sufficient sums per arm; per transaction with `unit_col` the delta-method test of the ratio of totals replaces the order-level routes; per visitor the rows are summed per unit first (an empty metric is 0); z without bias correction; Fieller's interval for the relative lift; several arms: the global p-value is the smallest Bonferroni-adjusted p-value against the control; without `unit_col` today's numbers stay and per-transaction results get the new flag `orders_not_clustered`; a unit in two arms, a missing unit id or fewer than 2 units in an arm refuses; calibration module and R notebook 23; `added` and `changed` fragments. Prototype: with repeat buyers and a user effect the engine's per-transaction routes reach 5.6–35% false positives at a nominal 5%; the delta-method test on unit totals holds 4.0–6.2% from 50 buyers an arm. The per-visitor route on the export (one row per order) is affected too.
- **Implemented:** `ContinuousMetricConfig.unit_col`, `RatioSums` and `ContinuousMetricEngine.ratio_test_from_sums` (`foe/continuous/ratio.py`, primitive in `foe/stats/ratio_metric.py`), the flag `orders_not_clustered`, `AnalysisSettings.unit_col`; calibration module `test_ratio_metrics` (41 cells, about 30 s: each tail 1.8–3.0%, interval misses 4.4–5.7%, three or four arms 3.4–4.4%; the engine without `unit_col` 35.8% with repeat buyers, as a reference row); R notebook 23 (254 checks).

### B2 ✱. Sequential and group-sequential tests for continuous and ratio metrics ☑

- Today the sequential test (`foe/sequential/engine.py`) and the group-sequential design use only a
  pooled binomial variance.
- A normal-mixture sequential test on the mean difference (Welch variance), with optional
  regression adjustment.
- A Bayesian model for continuous metrics with a Normal-Inverse-Gamma prior.
- [Derivation note](derivations/sequential-means.md), decisions 1–12 made (all three parts in this
  item; Welch's plug-in variance; cumulative sums as input; τ from an absolute MDE; group-sequential
  information from the units; p-values and intervals as in C1.17; heavy tails with unequal arms as
  strict expected failures; release in stage 4; Lin's adjustment with the population term, one
  covariate; Bayesian routes as in C1.11, reference prior by default, in `BayesianEngine`).
  Implemented in three PRs: (a) the sequential tests of means and ratio metrics, **done**
  (`process_mean_trajectory` on both engines; at most 2.4% and 5.4% with equal arms, 37 strict
  expected failures per visitor and 21 for ratios, all with unequal arms or tails; R notebook 24);
  (b) regression adjustment, **done** (the covariate sums `sum_covariate`, `sum_covariate_sq`,
  `sum_covariate_cross` on both engines, `metric_kind` "adjusted_mean"; adjusted and unadjusted
  rates within 0.6 points, variance 0.74–1.00 of the unadjusted, the population term needed when
  slopes differ; 20 strict expected failures, all group-sequential with a 1:4 split; R notebook 24
  part E); (c) the Bayesian model, **done** (`BayesianEngine.run_mean_analysis` on rows and
  `run_mean_analysis_from_sums` on nine sums per arm; the hurdle model on the logs when every arm
  looks lognormal, else the model on the values, reported as `route`; each side of P(beat control)
  2.5–5.8% on lognormal revenue with either split, one side up to 9.7% on Lomax with a 1:4 split;
  R notebook 24 part F). Prototype: with equal arms the mSPRT with Welch's plug-in variance stays at or
  below 2.7% and the group-sequential test at or below 5.8% (fixed-horizon Welch 5.5%) on lognormal
  and Lomax revenue with daily looks; with unequal arms and heavy tails both exceed the fixed-horizon
  test's rate (up to 28%, fixed 16.5%), the C1.11 limit. Ratio metrics the same. Lin's adjustment with
  the population term keeps the rates and lowers the variance to 0.75–0.99. The Bayesian model on the
  values has Welch's skew (one tail up to 19.7%); a hurdle model with the Normal-Inverse-Gamma prior on
  the log values holds on lognormal data (at most 6.1%).

### B3 ✱. Metric roles and corrections ☑

- Primary, secondary and guardrail metrics, with Holm, BH or e-BH across metrics.
  `foe/stats/multiple_testing.py` already has BH; only the interaction screen uses it.
- Guardrails as threshold or non-inferiority tests (reusing `foe/frequentist/confidence.py`).
- Guardrail outcome `regressed` / `non_inferior` / `inconclusive`, plus `guardrail_inconclusive`.
- Gatekeeping continues in C2.2.
- [Derivation note](derivations/metric-roles-rope.md), with B4; decisions made (§12): results of
  any engine attached to `analyze()` as secondaries and guardrails; Holm by default across the
  secondaries (BH, BY and e-BH as options); guardrails as non-inferiority on the reported
  interval, with no correction (intersection-union); strict guardrails in the recommendation.
- **Implemented** (2026-12-24): `analyze(secondary=..., guardrails=..., metrics=...,
  metric_correction=...)` with `MetricSpec`, `MetricEffect`, `SecondaryMetric` and
  `GuardrailMetric`; `holm`, `benjamini_yekutieli` and `e_bh` in `foe/stats/multiple_testing.py`;
  plan fields `metrics` and `metric_correction`; the strict guardrail rule in the recommendation
  (`rule_version` "4"); calibration module `test_metric_role_rates`; R notebook 25 (11,029 checks,
  base R). Settled during implementation: [note §13](derivations/metric-roles-rope.md).

### B4. Region of practical equivalence ☑

- Minimum meaningful lift, absolute or relative.
- `rope_status` (`above_rope` / `inside` / `inconclusive`), used by the recommendation.
- Not a fix for the winner's curse (C7.2).
- [Derivation note](derivations/metric-roles-rope.md) §6, with B3: four statuses (adding
  `below_rope`) from the comparison's interval, the equal-tailed interval for the Bayesian method.
- **Implemented** (2026-12-24): `analyze(rope=RopeSettings(...))` → `AnalysisResult.rope`
  (`RopeCheck`: effects, four statuses, level) for every method; a secondary's ROPE in its
  `MetricSpec` (`rope_status`); `AnalysisPlan.rope`; `BayesianResult.ci_diff`, `ci_relative`
  and `ci_tail`, the equal-tailed posterior intervals; the ROPE rule in the recommendation
  (decision 11, within `rule_version` "4"); calibration module `test_rope_rates`; R notebook 25
  parts F and G. Settled during implementation: [note §13](derivations/metric-roles-rope.md).

### B5 ✱. CUPED with several covariates, and CUPAC ☑

- Several covariates plus an external prediction column; K-fold cross-fitting; a missing-value
  indicator.
- Gating flags: `covariate_imbalance` (a covariate differs across arms at p < 0.001);
  `covariate_leakage_suspected` (a covariate equals the outcome, or R² ≥ 0.99).
- Extends `foe/frequentist/adjustment.py`. Lands as C3.1 ([derivation note](derivations/regression-adjustment.md)). Done in C3.1: K-fold cross-fitting moved to C3.2 (a prediction column trained without the experiment's data is a covariate).

### B6 ✱. Stratified analysis ☐

- Stratum-weighted overall effect.
- SRM inside each stratum at p < 0.001/S (`stratum_srm_detected`).
- Cochran's Q plus pairwise contrasts with a correction.
- Builds on `SRMEngine.diagnose_segments`. Continues in C5.3.

### B7 ✱. Novelty effects ☐

- Cohorts by first-exposure week, each measured over an equal post-exposure window, keeping only
  units whose window has closed; then B6 with the cohort as the stratum.
- Never by differencing cumulative looks.
- Documented limits: low power; later cohorts may be different users.
- Optional cohort SQL builder in `foe/data/sql/experiments/`.

### B8 ✱. Quantile treatment effects ☐

Median, p95: one value per randomized unit, bootstrap CI, usable as a guardrail.

### B9 ✱. Difference-in-differences ☐

Done in full as C4.1.

### B10. Planning ☐

- Cluster design effect: ICC, cluster size, coefficient of variation of cluster sizes.
- Sample size for group-sequential and Bayesian designs.
- Duration rounded up to whole weeks.
- Simulation-based power continues in C2.11.

## 6. Part C — Inference beyond the basic A/B test

### C1. Trust infrastructure (first; it applies to everything after)

| ID | Item | Status |
|---|---|---|
| C1.1 | **One primary analysis**, named before data is seen. The other engines are reported as sensitivity checks, and `methods_disagree` is flagged when their conclusions differ. Done: [design note](design/primary-analysis.md) (decisions in §9); `analyze(sensitivity=[...])`, `methods_disagree`, reference rows in `test_methods_disagree`. | ☑ |
| C1.2 | **Pre-registered analysis plan object**: metrics and roles, estimand, method, alpha, MDE, correction, looks, planned n, covariates. Hashed; each analysis checks itself against the plan and flags `metric_added_post_hoc`, `alpha_changed`, `stopped_before_plan`, `covariates_changed`. Done: [design note](design/analysis-plan.md) (decisions in §10); `AnalysisPlan` with `plan_hash()`, `analyze(plan=..., plan_hash=..., metric=...)`, `AnalysisResult.plan_check`, six diagnostic flags; `covariates_changed` waits for covariates in `analyze()`. | ☑ |
| C1.3 | **Calibration as a CI gate**: Monte Carlo false-positive rate and coverage for every estimator on a fixed grid (base rates, n, splits, tail heaviness). The build fails outside tolerance. Feeds A10. Done for every existing engine before A4b, starting with the mSPRT (done: 252 cells, false positives at most 2.3% at a nominal 5%; the futility text no longer rules out effects below the MDE), then group-sequential (done: 445 cells; cells with unequal arms over or near the tolerance are marked as expected failures until C1.9), then the fixed-horizon z-test with `ci_diff` and `ci_relative` (done: exact cells, 870 tests; with unequal arms 149 cells failed until C1.10 replaced the test and intervals; 4 sparse cells remain expected failures; the C1.5 checks moved in), then Boschloo (done: exact cells, 784 tests; the test keeps alpha at every base rate, at most 4.99%; its Newcombe and MOVER intervals miss too often on one side at small counts, 96 tail cells marked as expected failures until C1.10; R notebook 11 checks the exact rates of both slices in base R), then the continuous-metric engine (done: 422 tests, about 2 minutes; 220 cells fail with heavy tails or unequal spread, 177 strict expected failures until C1.11; R notebook 12 checks the routes in base R and six cells on R's draws; after C1.11 700 tests with Lomax cells, about 2 minutes with the designs computed in parallel, 237 strict expected failures for heavy tails, `HEAVY_TAILS`), then Lin's adjustment and the reduction factor φ (done: 603 cells, about 70 s; equal arms keep alpha; with unequal arms the HC3 z-test is skewed against the smaller arm, on conversions up to 19.6% at a nominal 5% with 0.5 expected conversions, 73 strict expected failures under new item C1.13 with the heterogeneous-slope cells, 35 lognormal cells in `HEAVY_TAILS`; φ's mean is 1 on binomial histories; the text that offered a CUPED variance ratio as φ is corrected, as that route rejects 16% at a pre-period correlation of 0.7; R notebook 14), then the Bayesian decision rules (done: 332 tests, about 1¾ minutes, exact; with the flat prior and equal arms the "Strong Winner" rule (`prob_beat_control` ≥ 0.95) fires in at most 5% of null experiments; with unequal arms the shared Beta prior favours the smaller arm, up to 8.4% at a 1% base rate, and an informed prior after the rate has drifted up to 10.4%; `mc_margin` covers 77% under a lift prior the data contradict; 15 strict expected failures under new item C1.15; three challengers, lift priors away from 0 and the monetary rules as reference rows; R notebook 15). C1.3 is done for every existing engine. [Design note](design/calibration-gate.md). | ☑ |
| C1.4 | **Property-based tests**: scale and shift invariance, invariance to relabelling arms, degenerate and extreme inputs (0%, 100%, n = 2, values around 1e12). [Design note](design/property-tests.md). **Done**: 206 property tests in `tests/properties/` for every engine (about 32 s, default suite); precision at large offsets fixed (ANOVA and post-hoc means centred, Lin's continuous outcome fit around its mean), overflow raises a `ValueError`, Monte Carlo draws no longer depend on arm order (a stream per arm, Bayesian engine and lognormal route); the score interval for the difference fixed for very unequal arms (limits matched a 60-digit reference only after the fix; 11 of 861 against 13 of 13 gave −1 for −0.99324); small fixes to the Welch inference, the planners, forecasting cross-validation, three charts and the SQL builders' regex filter (a raw literal a backslash could close early); forecast intervals not reproducible, new item C1.18. | ☑ |
| C1.5 | **Relative-lift intervals.** FOE reports relative lift as a point only; dividing `ci_diff` by the control rate undercovers for gains (91% at +30%, 83% at +100%). Fieller interval in `run_synthesis` and Lin's adjustment, MOVER with Wilson limits for Boschloo and degenerate counts, as `ci_relative`. Additive: `warning` is unchanged; missing or unbounded intervals get flags with A1. The log-ratio option follows once it has two open sources. [Derivation note](derivations/relative-lift-intervals.md). | ☑ |
| C1.6 | **Worked case library**: published textbook and paper examples reproduced as tests. [Design note](design/worked-cases.md). **Done**: `tests/worked_cases/`, nine modules, one per source (14 tests, about 2 s, default suite), listed on the [worked cases page](../worked-cases.md): the NIST/SEMATECH e-Handbook's ANOVA, Tukey, Kruskal–Wallis (after the tie correction), Levene (the printed value is off in the sixth decimal; FOE matches exact arithmetic) and pooled t; Welch's ANOVA (Delacre et al. 2019); the two-proportion sample size (Kim 2016); an SRM check (Fabijan et al. 2019); and the five published checks moved from the unit tests. Least squares (`ols_hc3`) scales its columns before the SVD: badly scaled designs lost digits and could drop a column without notice. Engines without a published case are listed in the note, §6. | ☑ |
| C1.7 | **Calibrated statements.** (a) Reported probabilities are calibrated: data simulated from the prior in use, results binned by `prob_beat_control` / `prob_being_best`, and the share where the challenger truly is better (or best) matches each bin, as a reliability table on the A10 page. With a lift prior, calibration holds only when the data come from that prior; the table says so. (b) Conclusion texts are tested against their fields: no winner, direction, significance or probability wording that the fields do not support, in every engine. **Done** ([design note](design/calibrated-statements.md)): under the prior in use every bin of `prob_beat_control` and `prob_being_best` holds within 4 standard errors (`test_bayesian_reliability`, 108 gated bins, about 40 s; R notebook 19, 38 checks); in a world of small effects reports of 95% or more are right in as few as 66% (reference rows, risk-flags page; repair is C1.16); every conclusion generator follows the rules of the note's §5 (no actions, no absence-of-effect claims, numbers from fields, nothing rounds to 100.0% or p=0.0000), checked by `tests/test_conclusion_statements.py`; Bayesian labels "Likely better" / "Likely worse", "Asymmetric Bet" removed; the one-sided `LESS` monetary text said "at most" where its interval gives "at least" (fixed). | ☑ |
| C1.8 | **Group-sequential boundaries.** `GSDEngine` tests each look at the normal quantile of the *cumulative* alpha spent, so its `status` is anti-conservative: under the null at a nominal 5%, 4 equally spaced looks give 5.9% false positives (O'Brien–Fleming-type) and 9.0% (Pocock-type), 10 looks 6.9% and 12.0%. Replaced by boundaries that spend only the increment given no earlier crossing (recursive numerical integration); also the published two-sided O'Brien–Fleming-type function, Šidák across challengers, and one-sided tests. R check in notebook 09 (117 checks, base R). [Derivation note](derivations/group-sequential-boundaries.md). Found while drafting the [A4 note](design/analyze-facade.md); done before A4 (stage 2), released as a fix in 2.x. | ☑ |
| C1.9 | **Two-proportion statistic with unequal arms.** The pooled two-proportion z is skewed in its far tail when the arms differ in size, so one-sided tests in favour of the smaller arm exceed alpha and the other direction falls short. Group-sequential: up to 12.4% at a nominal 5% (1:4 split, Pocock-type, three challengers), 9.2% with one challenger; equal arms keep alpha. Fixed horizon, exact in base R: 2.005% at a nominal 1.67% (1:4, 1,400 and 5,600 visitors, 1% base rate). The boundaries are not the cause (they match base R to four decimals). A waiting rule, the unpooled z and an arcsine transform do not fix it. A different statistic, from its own derivation note; R check by exact enumeration of binomial outcomes; released as a fix. Found by the C1.3 calibration suite, which carries the affected cells as expected failures ([design note](design/calibration-gate.md) §5.3). [Derivation note](derivations/two-proportion-skewness.md): the skewness-corrected score of Laud (2017) passes all 432 two-sample cells; one-sample tests (also defective with the old statistic, up to 11.4%) are right on average; exact rates still swing around alpha at small counts (up to 6.6% at a single sample size with 10–40 expected conversions, 5.3% with 300–1,000), and six calibration cells (20 visitors a day, "less") are non-strict expected failures. `sparse_conversions` on trajectories. R check in notebook 10 (base R). | ☑ |
| C1.10 | **Two-proportion statistic and intervals at a fixed horizon.** The fixed-horizon z-test (`run_synthesis`) uses the unpooled Wald SE, skewed the other way from C1.9's pooled z: the direction against the smaller arm rejects too often. Exact rates at a nominal 5%: 7.4% for "less" with 12.5 expected conversions in the smaller arm (1:4), 6.1% with 50, where `sparse_conversions` is not raised; two-sided up to 10%; three challengers 7.0%. `ci_diff` (Wald) and `ci_relative` (Fieller) miss on the same side. Equal arms keep alpha except at about 2 expected conversions an arm. The C1.9 statistic at a fixed horizon leaves 2 of 108 null cells over the band (both sparse) against 26. Candidate fix: the skewness-corrected score test with Laud's (2017) intervals for the difference and the ratio (Appendix A.1, A.2), from its own derivation note; open questions there: the reduction factor φ, runtime (the intervals need a root search), and consistency of `ci_relative` with `is_significant`. Also Newcombe's (`ci_diff`) and MOVER's (`ci_relative`) intervals, reported by `BoschlooEngine` and used by `run_synthesis` when both arms are at 0% or 100%: at small counts their tails are unequal, favouring the smaller arm (one-sided bound missing 9.9% at a nominal 5% with 20 : 5 visitors), and `ci_diff` can disagree with Boschloo's exact test (up to 7.3% of tables under the null); whether Boschloo's interval should be derived from its test is for the note. Found by the C1.3 calibration suite ([design note](design/calibration-gate.md) §6.4, §7.4). Done with C1.11, before the Lin and Bayesian slices. **Fixed-horizon part done** ([derivation note](derivations/fixed-horizon-score.md)): `run_synthesis` uses the corrected score test and Laud's intervals for the difference and the ratio (eq. (3) inverted; N/(N − 1) included; φ keeps the standardized skewness); null cells over the band 26 → 2 of 108, interval tails over 0 two-sided and 6 one-sided, all at 2–2.5 expected conversions; R notebook 13. **Boschloo part done** ([derivation note](derivations/boschloo-intervals.md)): `BoschlooEngine` reports exact unconditional score intervals by the tail method (Chan–Zhang, as given by Agresti & Min 2001), each limit the outermost crossing found by bisection and a scan for accepted islands at a step of 0.5% of the half-width; the 96 strict expected failures are gone, no interval cell is over its nominal level (two-sided at most 2.49%, one-sided 4.90%); islands narrower than the step can be skipped (largest measured tail 2.52% against 2.5%; an exact island search is possible future work); wider by 1–18%; about 4 s a challenger at 100 : 400 and 20 s at 1,000 : 1,000; R notebook 16. | ☑ |
| C1.11 | **Continuous tests of means: dispersion per arm and heavy tails.** Found by the C1.3 calibration suite ([design note](design/calibration-gate.md) §8.4), on lognormal data with equal means at a nominal 5%. (1) The Gamma route (per transaction), the two-part hurdle (per visitor) and the negative-binomial test use one dispersion for all arms; when the arms' spreads differ the test rejects far too often if the smaller arm has the heavier tail and far too rarely otherwise: per visitor 21.8% with 10,000 and 2,500 visitors, 22.3% with 40,000 and 10,000 (it does not shrink with the sample), 1% the other way; negative binomial 16.2%. (2) Welch's ANOVA, Games-Howell and the monetary z-interval exceed alpha on heavy tails (lognormal shape 1.5) when the arms differ in size or shape: per visitor up to 29.4%, about 9% at 2,000 and 500 rows, up to 40.7% with 12-row arms; it shrinks as the sample grows; winsorizing at the 1st/99th percentiles does not remove it (9.7%). Fix from its own [derivation note](derivations/continuous-means.md) (decisions recorded): a dispersion per arm in the Gamma test of means (both units, Welch's reference on the log means; `dispersion` one value per group); the NB2 test of means becomes Welch's on the counts; non-normal data whose log values pass D'Agostino's test get Krishnamoorthy and Mathew's (2003) lognormal test of means (generalized variable, 100,000 draws, fixed seed; more than two arms by an overall test from the same draws, checked by an R oracle; per visitor a normal draw for log p), with intervals for the difference and the ratio. Heavy tails that are not lognormal have no fix: Bahadur and Savage (1956) rule out any test of a mean that holds over all such distributions, and an Edgeworth correction, a cubic transform, the bootstrap-t, a skewness flag and a generalized Pareto tail (Taddy, Lopes and Gardner 2016) all fail at these sizes; the remaining cells become strict expected failures (`HEAVY_TAILS`) and the docs state the rates. Lomax cells join the grid. Release 3.2.0 (A4b moves to 3.3.0). Done right after the continuous calibration slice, with C1.10, before the Lin and Bayesian slices. **Done** (note §4.6, §9): the shared-dispersion error is gone (Gamma per visitor 12.7% → 5.9% from 2,000 to 160,000 control visitors, no rates near 0%); the heuristic route at most 7.1% on lognormal data (was 40.7%; lognormality check at a Šidák level per arm); counts at most 7.4% (was 16.2%); Lomax cells up to 16.5%; 237 strict expected failures in `HEAVY_TAILS`; new optional field `mean_comparisons` and a `run_business_case` option; R notebook 12 (209 checks) with an oracle for the lognormal test. | ☑ |
| C1.12 | **Sample size from the tail of historical data.** A pre-test option that plans the sample size of a test of means from the skewness of historical data (the first-order Edgeworth term of the Welch statistic gives the size at which the tail error is below a chosen ε), for heavy-tailed metrics whose tail the experiment itself cannot estimate (C1.11 §3.3). Its own derivation note; sources to be found under the two-tier rule (Gong et al. 2025, arXiv:2510.23666, CC BY, derive such a size). [Derivation note](derivations/tail-sample-size.md), decisions in §10: under the null both arms have the history's distribution, so the first-order term is proportional to the difference in arm sizes and vanishes with equal arms; the size binds only with unequal allocation, which the planners do not offer yet; FOE adds `allocation` to the continuous planner and a new `calculate_tail_sample_size` (first-order size, ε as a share of the nominal tail, default 0.2; skewness supplied or from a history, reported as a lower bound with a growth ratio); R notebook 20 and a calibration slice. **Implemented 2026-12-19**: `calculate_tail_sample_size` and `allocation` in `calculate_fixed_sample_size_continuous`; in the calibration slice (16 cells, 1:4 and 1:9) the tail error at the planned size reached up to 1.3·ε; R notebook 20. | ☑ |
| C1.13 | **Lin's adjustment: unequal arms and the population effect.** Found by the C1.3 calibration suite ([design note](design/calibration-gate.md) §9.5). (1) With unequal arms the HC3 z-test and its intervals are skewed against the smaller arm, as C1.10 found for the Wald test: on conversions, at a nominal 5%, 19.6% for "the smaller arm is lower" with 0.5 expected conversions in it, 12.3% with 2.5, 7.6% with 12.5 (23.1% family-wise with three challengers); `ci` tails up to 23.6% at a nominal 2.5%. The fixed-horizon score test does not carry over, as it needs counts. Candidate directions, none checked against a source yet: a skewness correction of the regression statistic from the HC residuals' third moments, or a wild-bootstrap reference (Lin 2013, remark (iv) after Theorem 2). (2) The estimand is the effect in the population (design note decision 20): when the slopes differ, the sandwich variance lacks the covariate mean's term (b₁ − b₀)ᵀ Σₓ (b₁ − b₀)/N (each `ci` tail 3.2–4.1% at a nominal 2.5%, not shrinking with n). Its own derivation note, sources under the two-tier rule; R check; released as a fix. Heavy tails stay in `HEAVY_TAILS` (C1.11). Implemented 2026-12-16 ([derivation note](derivations/lin-unequal-arms.md)): binary outcomes get a skewness-corrected score with the binomial variance at a restricted least-squares fit, and intervals that invert it (false positives at most 5.3%, tails at most 3.1%); every outcome gets the covariate mean's term (Ye et al. 2023; slope cells 2.3–2.7%); R notebook 17. | ☑ |
| C1.15 | **Bayesian engine: the shared Beta prior and the Monte Carlo margin.** Found by the C1.3 calibration suite ([design note](design/calibration-gate.md) §10.4). (1) `BayesianEngine` gives every arm the same Beta prior, and an arm with fewer visitors is pulled further towards the prior's mean, so the smaller arm is favoured when that mean is far from the true rate. Under the null, "Strong Winner" (`prob_beat_control` ≥ 0.95) fires in 8.4% of experiments at a nominal 5% with the default Beta(1, 1), a 1% base rate and 50 : 200 visitors, 6.0–6.2% with 250 : 1,000 and 1,250 : 5,000; with an informed prior from `get_informed_beta_prior` (10,000 pseudo-observations) after the rate has drifted by a tenth, 10.4%, by a third, 80%. Jeffreys's Beta(½, ½) removes most of the flat prior's skew (at most 6.0% from 2.5 expected conversions up). Fix proposed in the [derivation note](derivations/bayesian-priors.md): a default prior N(0, 1) on the log lift (no per-arm Beta prior holds the grid, Jeffreys's included), and history split between the arms in proportion to their visitors. (2) `mc_margin` uses the Kish effective sample size, which understates the Monte Carlo error when the lift prior's weights depend on the event: 77% coverage at a nominal 95% under a lift prior the data contradict. Fix proposed: a Monte Carlo standard error per quantity from the self-normalised importance-sampling variance (Owen, eq. (9.9)). Done ([derivation note](derivations/bayesian-priors.md)): without a lift prior the engine uses N(0, 1) on the log lift, so "Strong Winner" fires in at most 5.25% on the grid; `history=` splits history between the arms by visitors (at most 5.0% after any drift on the grid); `prob_beat_control_mc_se` and `prob_being_best_mc_se` from Owen's eq. (9.9) cover 94–96%; `get_informed_beta_prior` and `mc_margin(p, ess)` deprecated; R notebooks 18, 15 and 03. | ☑ |
| C1.16 | **A lift prior from past experiments.** The Bayesian probabilities are calibrated only under the prior in use (C1.7): when the user's true effects are much smaller than the lift prior allows, reports of 95% or more are right in as few as 66% of experiments (true lifts about ±2%, 5,000 visitors an arm, default prior), and the narrow prior helps little. Estimate the spread of true lifts from the user's past experiments (their observed lifts, corrected for each one's noise) and offer it as the lift prior, with the reliability module's worlds as its check. Needs its own derivation note. After C1.7; does not block A4b. [Derivation note](derivations/lift-prior-history.md), decisions in §10: a zero-centred scale mixture of normals fitted by maximum likelihood; centre 0 (no likelihood-ratio gate for an estimated centre holds under fat tails); past experiments as counts, one row per comparison, a row without conversions in an arm refused; at least 10 past experiments; `estimate_lift_prior` returns a `MixtureLiftPrior` that `lift_prior=` accepts; under it the engine adds draws until the Monte Carlo standard error is at most 0.005 (up to 10 times `n_samples`); calibration gate cells from 30 past experiments and R notebook 22; `added` fragment. Prototype (closed-form posteriors on the log lift, 7 worlds, 10–300 past experiments): a zero-centred scale mixture of normals fitted by maximum likelihood is right in 0.94–0.98 of its reports of 0.95 or more from 30 past experiments in normal and fat-tailed worlds (default prior: 0.75–0.91); normal priors fail on fat tails (0.81–0.86 at Bing's tail coefficient); estimators with a free centre collapse below 100 past experiments; worlds of mostly harmful or mostly null changes stay at 0.81–0.94; a narrow fitted prior lowers the engine's effective sample size to as little as 555 of 100,000 draws. **Implemented:** `estimate_lift_prior`, `MixtureLiftPrior` (`foe/bayesian/priors.py`), the weights by a log-barrier interior-point method (within 1e-7 of the maximum; EM stopped up to 0.004 short), the draw top-up in `foe/bayesian/draws.py` for all three engine methods, `LiftPriorSettings.scales`/`weights`, new flag `low_effective_sample_size`; calibration modules `test_lift_prior_history` (10 gate cells, share wrong of reports of 0.95 or more at most 0.05: measured 0.002–0.073) and `test_lift_prior_history_reference` (K = 10, shifted and spike worlds: 0.78–0.91 right); R notebook 22 (91 checks). | ☑ |
| C1.14 | **Forecasts from less than two years of daily history.** The forecasting engine (`ForecastingEngine`) always fits yearly seasonality, and so does the pre-test seasonal forecast (`run_seasonal_forecast`, which accepts 14 days of history). With less than a year of daily data the yearly terms are not identified, and the forecast extrapolates them. A pilot with 8 simulated series per cell (200 visits a day, a weekly cycle, a slight trend, a 30-day horizon, error measured against the true mean): with no yearly pattern in the data and 120–240 days of history, the mean absolute error is 7–16% with yearly terms on (worst series 31%), against 1–2% with them off. With 60 days the forecasts are off by multiples (mean error 4 to 11 times the level). With a true yearly swing of ±20% the error is 14–26% against 3–7%, and at 364 days the two settings are close (3–7% against 1–6%). The default is also slow: with multiplicative seasonality each cross-validation refit takes about 8 s, which is why the forecasting tests use two years of history (progress log, 2026-12-15). Separately, the 95% intervals covered only 55–81% of the held-out days even with yearly terms off; the cause is not investigated yet. Fix: fit yearly seasonality only when the history is long enough, or let the caller choose and flag short history. Then check the default seasonality mode and test interval coverage. The fix comes from its own design note, with a calibration slice for forecast error and coverage and sources under the two-tier rule. Found while shortening the test run. [Design note](design/short-history-forecasts.md), decisions in §9: below a year yearly terms only do harm (14–60 days: off by multiples of the level; 120–240 days: 6.5–13% against 1.5–6.1%); from a year on the better setting depends on the data, and choosing it on the last `periods` points of the history comes within 0.1 point of the better fixed setting in 18 of 24 cells; the short intervals at 14–60 days (coverage 0.40–0.87) leave out parameter uncertainty, and posterior sampling gives 0.95–1.00 at 1–7 s a target; the 8 s cross-validation refit did not reproduce (0.4–0.7 s a fit). Fix: no yearly terms below a year and a holdout choice from a year on, at every granularity (replacing the monthly 24-period warning); a caller override `yearly_seasonality` (True below a year warns); posterior sampling for the final fit by default (`interval_method="map"` to opt out); a seed on both routes, echoed (C1.18 folded in); `changed` fragment. **Implemented** (2026-12-19): the rule in `foe/forecasting/history.py`, shared by both routes; posterior intervals and a seed on both; every maximum a posteriori fit uses LBFGS, because the model's own choice under 100 rows took about 8 s on two years of monthly data with yearly terms; calibration slice in four modules on four CI runners, all 20 cells passing: the default call's error is within 2 points of the better fixed setting, and coverage is 0.93–0.99 without a yearly pattern ([reference](../reference/forecasting.md)). | ☑ |
| C1.17 | **Always-valid and repeated p-values and confidence intervals.** The mixture sequential test reports its LLR against a boundary and the group-sequential test its z against a boundary, but neither reports a p-value or an interval that stays valid however often the caller looks (an always-valid p-value and interval for the mixture test, a repeated p-value and repeated interval for the group-sequential test). Needs its own derivation note, an oracle and calibration; when done, both p-values join A2's `EvidenceKind` (`always_valid_p_value`, `repeated_p_value`). From the [A2 note](design/recommendation.md) §10, decision 7. [Derivation note](derivations/sequential-p-values.md), decisions in §10 (the lead options, with confidence intervals in scope): the mSPRT p-value as the running minimum of 1/Λ per look and its interval by inverting the LLR at the restricted rates (running intersection); the repeated p-value once per challenger at the stopping or last look (Brent on log α over the boundary recursion); repeated intervals per look from the skewness-corrected score at the look's boundary, difference and relative lift; unadjusted p-values against `alpha_per_comparison`; new fields optional. Prototype: the p-values at or below their levels (0.001–0.2) on the mSPRT grid (144 cells) and within 2.4 standard errors on the group-sequential grid (64 cells); the intervals' simultaneous non-coverage at most 0.026 (mSPRT, 64 cells) and 0.059 (group-sequential, 96 cells) at α = 0.05; each excludes 0 exactly when the test crosses. Implemented 2026-12-23 (`foe/stats/mixture_sequential.py`, `foe/sequential/inference.py`): the calibration modules `test_msprt` and `test_gsd` measure the p-values at four levels and the intervals' coverage (at most 0.021 over 72 mSPRT cells, 0.053 over 96 group-sequential cells, at α = 0.05); R notebooks 06 and 09 at 309 and 227 checks. | ☑ |
| C1.18 | **Reproducible forecast intervals.** `ForecastingEngine.fit` and `TrafficForecastingEngine.run_seasonal_forecast` draw their intervals from unseeded random state, so the same call gives bounds that differ by up to 14% (60 days of history, 30-day horizon); the point forecast is deterministic. Give the forecasting engines a seed (or draws of their own) without changing global random state, and echo it in the result as the Bayesian engine does. Found by C1.4 ([design note](design/property-tests.md), status); `test_the_same_call_gives_the_same_interval` is a strict expected failure until then. Folded into C1.14 ([design note](design/short-history-forecasts.md), decision 5): posterior sampling adds random draws, so both routes get their seed there. **Done in C1.14**: `seed` on both routes, echoed in the result; the caller's random state is restored; the strict expected failure is now a passing test. | ☑ |
| C1.19 | **A method switched after stopping early.** The analysis plan holds a fixed or exact primary at `continue_collecting_data` before the planned sample (C1.2 decision 9) and keeps `method_changed` diagnostic (decision 6); together they let a fixed or exact plan, stopped early and run with another method, ship. A switch to Bayesian is flagged `stopped_before_plan` but not held; a switch to a sequential method is not flagged as an early stop at all. Null simulation (base rate 3%, 20,000 planned per arm, 10,000 replicates): the plan ships 2.6%; looking at half with the Bayesian method and otherwise running the planned test ships 6.1%. [Design note](design/plan-method-switch.md), decisions in §8: the hold and `stopped_before_plan` follow the planned method as well as the used one, so a fixed or exact plan stopped early is held whatever method ran, `stop_and_rollback` included; a Bayesian plan keeps decision 9; `method_changed` stays diagnostic; `rule_version` "3", released as a change in behaviour (`changed` fragment). **Done:** `check` raises `stopped_before_plan` by the planned method too; `recommend` holds every challenger when the plan's or the used method is fixed or exact, keeping the used method's evidence and reading in the rationale; `docs/risk-flags.md` row; tests for every path of the note's §3. | ☑ |
| C1.20 | **Posterior draws that hold when the lift prior and the data conflict.** The engine draws each arm from its Beta posterior and weights the draws by the lift prior (C1.15). When the prior is much narrower than the data and the effect lies far outside it, few draws carry the weight: with a prior fitted on 10 past experiments close to a point mass (C1.16), a report can be 1.0 with a standard error of 0 where the posterior under the prior is about 0.6. The flag `low_effective_sample_size` (ESS below 1,000) catches most such cases, not all. Replace the proposal for a lift prior with draws from the prior's components times a normal approximation to the likelihood, reweighted by the exact Beta likelihood (the alternative of C1.16 decision 6), or another construction that keeps the effective sample size high; keep the C1.15 results where prior and data agree. Needs a short derivation note (the proposal, its weights, the flag's role afterwards), the C1.16 calibration modules with their screen check gated in every cell, and R notebooks 19 and 22 re-run. After C1.16; changes numbers only where the flag is set or the prior is narrow, so a `changed` fragment. [Derivation note](derivations/lift-prior-conflict-draws.md), decisions in §10 (the lead options throughout): a Laplace mixture over the prior's component combinations on (log control rate, log lifts) with a defensive share δ = 0.1 of the Beta posteriors; `MixtureLiftPrior` only; combinations kept by posterior mass, at most 256; top-up and flag unchanged; challengers in a canonical order for order-invariant results; the C1.16 `added` fragment extended (C1.16 is unreleased). Prototype against exact posterior probabilities (414 two-arm cases, 20 with three or four arms): today's draws err by up to 0.69 and fall below 1,000 effective draws in 26% of cases; the Laplace mixture errs by at most 0.0035, none beyond 4 standard errors, effective sample size 89,000 or more of 100,000, at most 0.25 s a two-arm call. Implemented 2026-12-22 (`foe/bayesian/conflict.py`): the conflict calibration module (54 cells against exact quadrature, largest error 3.2 standard errors), the C1.16 modules with the screen check gated everywhere, R notebook 22 at 145 checks. | ☑ |
| C1.21 | **Each challenger's mean against the control's on every route.** `mean_comparisons` came only from the lognormal and delta-method routes, so `analyze()` accepted or refused a revenue secondary or guardrail by the route its data took, and with three or more variants a revenue secondary could never be significant. Every route that tests means now reports each challenger's p-value and intervals. Done: [derivation note](derivations/continuous-means.md) §10. | ☑ |

### C2. A/B/n inference completeness

| ID | Item | Status |
|---|---|---|
| C2.1 | **Dunnett's test** for many-to-one comparisons, replacing Šidák as the default across arms (Šidák is conservative because the comparisons share a control). [Derivation note](derivations/multiplicity.md), with C2.2; decisions made (§12), the lead option in each. Implemented (§13). | ☑ |
| C2.2 | **Hierarchical testing**: fixed-sequence and gatekeeping from primary to secondary to exploratory metrics. [Derivation note](derivations/multiplicity.md), with C2.1; decisions made (§12), the lead option in each. Implemented (§13): the serial gate from the primary to the secondaries. | ☑ |
| C2.3 | **Equivalence (TOST)** next to non-inferiority. Covered by B4: the `inside` status is the two one-sided tests at the interval's level ([derivation note](derivations/multiplicity.md) §12, decision 14). | ☑ |
| C2.4 | **Non-compliance (CACE/LATE)**: assignment as the instrument, Wald/2SLS with robust SE, weak-instrument diagnostics; covers "assigned but never exposed". [Derivation note](derivations/exposure.md), with C2.5; decisions made (§12), the lead option in each. Implemented (§13): `analyze(exposure=...)`. | ☑ |
| C2.5 | **Triggered analysis and dilution**: the effect among triggered users and the site-wide effect with correct variance; `trigger_imbalance` (gating) when triggering rates differ across arms. [Derivation note](derivations/exposure.md), with C2.4; decisions made (§12), the lead option in each. Implemented (§13): `analyze(dilution=...)`. | ☑ |
| C2.6 | **Lee bounds** for differential attrition and outcomes defined only for some users (e.g. AOV among buyers). | ☐ |
| C2.7 | **Randomization tests** as an exact fallback for any statistic. | ☐ |
| C2.8 | **Exact anytime-valid 2×2 tests** (e-values) for low-traffic sequential testing. | ☐ |
| C2.9 | **Time-to-event outcomes**: Kaplan-Meier, log-rank, RMST difference, Cox HR with robust SE. | ☐ |
| C2.10 | **Ordinal outcomes**: proportional odds with an assumption check (NPS, ratings). | ☐ |
| C2.11 | **Simulation-based power** for any estimator (sequential, NB, hurdle, CACE, DiD). | ☐ |
| C2.12 ✱ | **Interference designs**: switchback with carryover handling; cluster randomization with CR2 SEs. | ☐ |

### C3. Regression adjustment and ML variance reduction

| ID | Item | Status |
|---|---|---|
| C3.1 ✱ | **Generalised regression adjustment**: many covariates, HC2/HC3, Lin's interacted form. Supersedes single-covariate CUPED (absorbs B5). [Derivation note](derivations/regression-adjustment.md); decisions made (§12), the lead option in each. Implemented (§13): `run_lin_adjustment(df, y, [covariates])`. | ☑ |
| C3.1b | **Power of the binary score test with skewed covariates**: the score's binomial variance at a linear fit exceeds the estimator's variance when the conversion rate is not linear in the covariates (1.5–2.4% at a nominal 5%, and less power than no adjustment), with one covariate as with several. [Derivation note](derivations/regression-adjustment.md) §5.3–§5.4. | ☐ |
| C3.2 ✱ | **Cross-fitted ML adjustment** with a pluggable learner and the B5 leakage check. | ☐ |
| C3.3 | **AIPW / double ML for the ATE in experiments**, reporting the variance gain over the unadjusted estimate. | ☐ |

### C4. Quasi-experimental designs ✱

| ID | Item | Status |
|---|---|---|
| C4.1 | **Modern difference-in-differences.** Two-way fixed effects only for the canonical 2×2. Staggered adoption: Callaway & Sant'Anna group-time ATT; Sun & Abraham event study; Borusyak, Jaravel & Spiess imputation. Diagnostics: Goodman-Bacon decomposition, negative weights, pre-trend tests, Rambachan & Roth sensitivity. Flags `pre_trend_violation` (gating), `negative_weights`, `few_clusters`, `influential_unit` (leave-one-out). | ☐ |
| C4.2 | **Synthetic control family**: classic, ridge-augmented, synthetic DiD. Placebo, permutation and conformal inference. Pre-period RMSPE and donor weights; `poor_pre_fit`. | ☐ |
| C4.3 | **Forecast-based interrupted time series**: native Bayesian structural time series (local level, seasonal, regression on control series). The Prophet engine as a sensitivity check. Placebo periods and residual checks. | ☐ |
| C4.4 | **Regression discontinuity**, sharp and fuzzy: local polynomial, MSE-optimal bandwidth, robust bias-corrected CIs; density/manipulation test; covariate continuity checks. | ☐ |
| C4.5 | **General IV**: 2SLS/LIML, first-stage F, Anderson-Rubin CIs; `weak_instrument`. | ☐ |
| C4.6 | **Selection on observables**: propensity scores with overlap diagnostics; AIPW; double ML (partially linear and interactive); entropy balancing / CBPS. Gating flags `overlap_violation` (extreme propensities), `covariate_imbalance_after_weighting` (SMD > 0.1). | ☐ |

### C5. Heterogeneous treatment effects and policy ✱

| ID | Item | Status |
|---|---|---|
| C5.1 | **CATE estimators**: S, T, X, R and DR meta-learners with pluggable learners; native causal forests (honest splitting, local centering, infinitesimal-jackknife variance). | ☐ |
| C5.2 | **Is the heterogeneity real?** Best linear predictor test (Chernozhukov et al.), GATES/CLAN, RATE/TOC (Yadlowsky et al.), with cross-fitting and honest splits. `heterogeneity_not_detected` gates every segment-level recommendation. Built before C5.1. | ☐ |
| C5.3 | **Hierarchical Bayesian segment effects** (partial pooling) replace raw per-segment p-values in reports. | ☐ |
| C5.4 | **Policy learning**: policy trees on doubly robust scores, with an out-of-sample policy value and CI. | ☐ |
| C5.5 | **Conformal intervals for individual effects** (Lei & Candès), labelled as prediction intervals, never as CATE CIs. | ☐ |

### C6. Sensitivity to unmeasured confounding

Required for every observational estimate. Lands with the first observational estimator.

| ID | Item | Status |
|---|---|---|
| C6.1 | Omitted-variable-bias bounds (Cinelli & Hazlett): robustness value, benchmarked against observed covariates. | ☐ |
| C6.2 | E-values (VanderWeele & Ding). | ☐ |
| C6.3 | Rosenbaum bounds for matched designs. | ☐ |
| C6.4 | Placebo and negative-control outcomes; failure raises `placebo_effect_detected` (gating). | ☐ |
| C6.5 | `fragile_to_confounding` when a confounder weaker than the strongest observed covariate would overturn significance. | ☐ |

### C7. Learning across experiments

| ID | Item | Status |
|---|---|---|
| C7.1 | Random-effects meta-analysis (REML, Hartung-Knapp). | ☐ |
| C7.2 ✱ | Empirical-Bayes priors fitted to experiment history, and winner's-curse correction of reported lifts; monetary projections use the shrunken lifts. | ☐ |
| C7.3 | Program-level impact: cumulative effect of shipped changes, corrected for the winner's curse, compared with a long-running holdout where one exists. | ☐ |
| C7.4 | Surrogate index for long-term effects (Athey, Chetty, Imbens & Kang); `surrogate_assumption_untested` without a validation set. | ☐ |
| C7.5 | Prior sensitivity for every Bayesian result (narrow/medium/wide); `prior_sensitive` when the conclusion flips. | ☐ |

### C8. Tests on samples

Hypothesis tests on samples outside an experiment: a rate or a mean against a stated value, and two
measurements on the same units: the hypothesis-testing part of FOE's goal (§1), for the tests a
caller needs on existing data. The trust rules apply unchanged.

| ID | Item | Status |
|---|---|---|
| C8.1 | **One-sample and paired tests for rates and means.** One rate against p₀, one mean against μ₀, paired rates (difference of the two measurements' rates against λ₀, McNemar's case at 0) and paired means (t on the differences), two- and one-sided, with intervals that invert the tests. A module of its own (`foe.hypothesis`), outside `analyze()`, no recommendation. [Derivation note](derivations/sample-tests.md), decisions in §10: one rate by the corrected score and its interval (`method="exact"` and `"mid-p"` on request, `sparse_conversions` below 5 events or non-events); one mean by C1.11's route (lognormal test when the log values pass the check, t-test otherwise; per visitor with C1.11's construction); paired rates by Tango's score test and interval (mid-p and exact on request at λ₀ = 0); paired means by the t-test on the differences; module `foe.hypothesis` with four functions and one result model; no multiple-testing correction (B3 applies when it lands); summaries accepted where the method allows; `added` fragment. Exact enumeration: the corrected score (C1.9) holds each tail of a single rate from 5 expected events (mean 0.025, maximum 0.043) and reaches 0.058 below; Tango's score interval holds paired rates from 5 expected discordant pairs (maximum 0.031 a tail) and gives McNemar's test at λ₀ = 0. Monte Carlo: the t-test on skewed data rejects "below μ₀" up to 0.28 a tail at 10 values and 0.048 at 10,000 (lognormal sd 1.5); the lognormal test (C1.11) holds 0.019–0.042 on lognormal data; skewed data that are not lognormal, and skewed paired differences, have no method that holds (Bahadur & Savage), and the docs state the rates. **Implemented** (2026-12-19): `foe.hypothesis` (`test_rate`, `test_mean`, `test_paired_rates`, `test_paired_means`) returning `SampleTestResult`; primitives in `foe/stats/sample_tests.py`, with Student's t and the binomial added to `foe.stats.distributions`; paired exact and mid-p report Tango's interval; calibration slice of exact enumerations and Monte Carlo cells (about 35 s), with the skewed cells as strict expected failures and the lognormal route at log sd 1.5 and 100 values (lower tail 0.041) as a non-strict one; R notebook 21 (4,738 checks, base R); worked cases from the NIST e-Handbook and Fagerland et al. (2013) ([guide](../sample-tests.md), [reference](../reference/hypothesis.md)). | ☑ |

### Not planned

Multi-armed bandits (low priority in the original analysis): useful mainly for short campaigns, and
outside the scope of inference.

## 7. Keep

FOE's strengths stay and are exposed through flags and the facades: Boschloo's exact test;
false-positive risk and FNDR; Gamma hurdle, negative binomial and two-part models; Welch ANOVA,
Tukey, Games-Howell and Dunn; the pairwise interaction screen across concurrent tests; Prophet
forecasting and seasonal MDE; BigQuery/GA4 extraction; R validation.

## 8. Order

| Stage | Items | Status |
|---|---|---|
| 1. Setup | This roadmap, then C1.5 | ☑ |
| 2. Contract | A1 ☑ → A3 ☑ → A5 ☑ → C1.8 ☑ → A4 ☑ → A2 ☑ (C1.8 is a fix to a shipped method, pulled forward) | ☑ |
| 3. Trust | C1.3 ☑ → C1.9 ☑ → C1.10 ☑ → C1.11 ☑ → C1.13 ☑ → C1.15 ☑ → C1.7 ☑ → C1.1 ☑ → C1.2 ☑ → C1.4 ☑ → C1.6 ☑ → C1.12 ☑ → C1.19 ☑ → C1.14 ☑ → C1.16 ☑ → B1 ☑ → C1.20 ☑ → C1.17 ☑ → C1.18 ☑ (B1 is pulled forward from stage 4: the continuous engine's default unit, per transaction, treats orders as independent, so its standard errors are too small with no flag; C1.20 before C1.17 so that C1.16 ships with its sampler fix; C1.19 is a fix to the plan check and the recommendation (C1.2, A2), next because it changes an action; C1.16 follows C1.7 and does not block A4b; C1.18 is a fix to the forecasting engines, which A4b does not use; C1.14 is a fix to a shipped engine that A4b does not use, so it does not block A4b; C1.3 for the existing engines, C1.9, C1.10, C1.11, C1.13, C1.15 and C1.7 come before A4b; C1.9, C1.10, C1.11, C1.13 and C1.15 are fixes to shipped methods, done once their notes are signed off; C1.13 after the Bayesian slice and Boschloo's intervals (C1.10); C1.11 and C1.10 right after the continuous calibration slice, before the Lin and Bayesian slices, per-visitor test first) | ☑ |
| 3b. Tests on samples | C8.1 ☑ (outside A/B; started 2026-12-19 while C1.14 is in review; does not block A4b) | ☑ |
| 4. A/B core | B2 ☑ → B3 ☑ + B4 ☑ → C2.1 ☑ → C2.2 ☑ → C2.4 ☑ → C2.5 ☑ | ☑ |
| 4b. Revenue and gates | C1.21 ☑ → release 3.9.0 ☑ → A12 ☑ → A7 + A8, in one design note (before the rest of stage 5: they decide what a caller can safely do, and covariate adjustment gains most on continuous outcomes, which A12 brings into the facade; B5/C3.1 landed before it) | ◐ |
| 5. Variance reduction | B5/C3.1 ☑ → C3.1b → C3.2 → C3.3 | ☐ |
| 6. Looks and data quality | A6, A10 (A7 and A8 moved to stage 4b) | ☐ |
| 6b. Typed API surface | A11 (a) → (b) → (c) → (d) → (e) (issue #46; breaking parts wait for a major release or ship next to the old methods; can start any time, as it changes no statistics) | ☐ |
| 7. A/B breadth | C2.6–C2.12, B6–B8, B10 | ☐ |
| 8. Quasi-experimental | C4.1 → C4.2 → C4.3 → C6 → C4.6 → C4.4 → C4.5 | ☐ |
| 9. Heterogeneous effects | C5.2 → C5.1 → C5.3 → C5.4 → C5.5 | ☐ |
| 10. Learning across experiments | C7.1 → C7.2 → C7.3 → C7.5 → C7.4 | ☐ |
| 11. Agent skill | A9, last, then updated after each stage | ☐ |

## 9. Done means

For every item:

- A derivation note in `docs/dev/derivations/`, checked at tier 1 or tier 2 (rule 3), with the
  tier recorded in the note. The docstring cites the primary source.
- An independent oracle check in `r_validation/` (or a Python oracle where no R one exists), plus
  hand-computed cases. Disagreements are investigated and documented, never resolved by loosening
  a tolerance.
- An entry in the calibration suite (false-positive rate and coverage).
- A JSON schema, NumPy-array output, and gating diagnostics wired into `risk_flags`.
- No code, text or fixtures from third-party libraries; neutral wording in code, docs and the
  changelog.
- The core install has no ML dependencies; the dependency-boundary and module-size tests pass.
- ML estimators are cross-fitted unless the caller explicitly disables it, which adds a flag.
- No segment or heterogeneity recommendation without C5.2 detecting heterogeneity; no observational
  estimate without C6 sensitivity output.
- This roadmap updated: item status, and a progress-log row.

## 10. Reading list { #reading-list }

The primary sources each item is implemented from, and the tier (rule 3) at which they are
expected to be checked. Every derivation note cites its sources from this list or adds to it.

**Access** says where a copy is expected to be:

- **Open**: a free copy is expected on arXiv, a working-paper series, an open journal or the
  author's page. Tier 1.
- **Paywalled**: no open copy known. Tier 2, unless free reading through a library or the
  publisher turns one up when the item starts.
- **Book**: a paid textbook. Tier 2, unless a library copy is available.

Nothing on this list is bought. Access was judged from general knowledge and is checked when the
item starts: look for a free copy of a Paywalled source first, and check that an open copy matches
the published version. A source turns ☑ once its derivation note has been checked against it.

### C1.5 (now)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Fieller (1954), *Some problems in interval estimation*, JRSS B 16(2) | Fieller interval | Paywalled; tier 2 via Franz (2007) and Deng et al. (2018) | ☑ |
| Katz, Baptista, Azen & Pike (1978), *Obtaining confidence intervals for the risk ratio in cohort studies*, Biometrics 34 | Log-ratio interval | Paywalled; tier 2 needs a second open source (only Zou & Donner 2008 so far) | ☐ |
| Zou & Donner (2008), *Construction of confidence limits about effect measures*, Stat Med 27(10) | MOVER for small counts | Open (author's page) | ☑ |
| Franz (2007), *Ratios: a short guide to confidence limits and proper use*, arXiv:0710.2024 | Fieller cross-check | Open | ☑ |
| Deng, Knoblich & Lu (2018), *Applying the delta method in metric analytics*, KDD | Delta method, Fieller cross-check | Open (arXiv) | ☑ |

### C1.6 (stage 3)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| NIST/SEMATECH e-Handbook of Statistical Methods, doi:10.18434/M32189 (§1.3.5.3, §1.3.5.10, §7.4.1, §7.4.3.3, §7.4.3.6, §7.4.7.1) | Worked cases: ANOVA, Tukey, Kruskal–Wallis, Levene, two-sample t | Open (NIST; reprint right with credit line) | ☑ |
| Delacre, Leys, Mora & Lakens (2019), *Taking parametric assumptions seriously*, International Review of Social Psychology 32(1), supplementary Appendix 1 | Worked case: Welch's ANOVA | Open (CC BY 4.0) | ☑ |
| Kim (2016), *Sample size calculation 2. Comparison of two independent proportions*, Restorative Dentistry & Endodontics 41(2) | Worked case: two-proportion sample size | Open (CC BY-NC 3.0) | ☑ |
| Fabijan et al. (2019), *Diagnosing sample ratio mismatch in online controlled experiments*, KDD | Worked case: SRM check | Open (authors' copy) | ☑ |
| NIST Statistical Reference Datasets (SRD 140), ANOVA and linear least squares | Numerical accuracy; findings recorded, not used in this phase | Open to read; no right to redistribute | ☑ (read) |
| Fay & Hunsberger (2021), *Practical valid inferences for the two-sample binomial problem*, Statistics Surveys 15; arXiv:1904.05416 | Candidate exact cases; a different interval construction, not used | Open (arXiv) | ☑ |
| Lydersen, Fagerland & Laake (2009), *Recommended tests for association in 2×2 tables*, Statistics in Medicine 28 | Boschloo p-values on worked tables | Paywalled; no authorized open copy found | ☐ |

### C1.3 (now)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Johari, Pekelis & Walsh, *Always valid inference: bringing sequential analysis to A/B testing*, arXiv:1512.04922 (v3) | mSPRT statistic (eq. 7), threshold and type I error control (eq. 8, Section 5.2) | Open | ☑ (Section 6.1, binary data, to confirm) |

### C1.9 (now)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Laud (2017), *Equal-tailed confidence intervals for comparison of rates*, Pharmaceutical Statistics 16(5) | Skewness-corrected score (eq. 2–3; Appendix A.1, A.4, A.5) | Open (accepted manuscript, institutional repository) | ☑ |
| Laud (2018), corrigendum, Pharmaceutical Statistics 17(3) | Only the odds-ratio method changed | Open (institutional repository) | ☑ |
| Gart & Nam (1990), *Approximate interval estimation of the difference in binomial parameters: correction for skewness and extension to multiple tables*, Biometrics 46 | Origin of the correction (attribution) | Paywalled | ☐ |
| Miettinen & Nurminen (1985), *Comparative analysis of two rates*, Statistics in Medicine 4 | Score statistic (attribution) | Paywalled | ☐ |

### C1.11 (after C1.3)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Bahadur & Savage (1956), *The nonexistence of certain statistical procedures in nonparametric problems*, Ann. Math. Statist. 27(4) | No test of a mean holds over all distributions with a finite mean | Tier 2: statements with proof in Shaikh's lecture notes (Chicago) and Canay's ECON 481-3 lecture 11 (Northwestern) | ☑ |
| Krishnamoorthy & Mathew (2003), *Inferences on the means of lognormal distributions using generalized p-values and generalized confidence intervals*, JSPI 115 | Lognormal test of means (eq. 2.5, Algorithm 1, §3) | Open (journal version on the first author's university page) | ☑ |
| Taddy, Lopes & Gardner (2016), *Scalable semiparametric inference for the means of heavy-tailed distributions*, arXiv:1602.08066 | Generalized Pareto tail (measured, not adopted) | Open (arXiv) | ☑ |
| Gong et al. (2025), *Beyond normality: reliable A/B testing with non-Gaussian data*, arXiv:2510.23666 | Cross-check of the Edgeworth term; C1.12 | Open (arXiv, CC BY) | ☑ |
| Tian (2005), *Inferences on the mean of zero-inflated lognormal data: the generalized variable approach*, Stat. Med. | Conversion share in the per-visitor lognormal test | No free copy retrieved | ☐ |

### C1.12 (stage 3)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Gong et al. (2025), *Beyond normality: reliable A/B testing with non-Gaussian data*, arXiv:2510.23666 | Skewness of the difference (eq. 1), Edgeworth terms (Theorem 1, eq. 5–6), minimum sizes (Theorem 3), plug-in moments (§4.2), lognormal example (§5.1, Table 1) | Open (arXiv, CC BY 4.0) | ☑ |
| Kohavi, Deng, Longbotham & Xu (2014), *Seven rules of thumb for web site experimenters*, KDD | Cross-check: rule 7 (355·s² per variant) and the equal-split remark | Open (authors' copy) | ☑ |
| Boos & Hughes-Oliver (2000), *How large does n have to be for Z and t intervals?*, The American Statistician 54(2) | Origin of Kohavi et al.'s rule | Paywalled; attribution only | — |

### C1.13 (after C1.3)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Lin (2013), *Agnostic notes on regression adjustments to experimental data: reexamining Freedman's critique*, Annals of Applied Statistics 7(1); arXiv:1208.2301v2 | Interacted estimator (§2.2), sandwich variance under the Neyman model (Theorem 2, §5), small-sample remark (iv), HC3 with a normal reference (§7.2) | Open (arXiv v2 = published version) | ☑ (checked for the C1.3 slice) |
| Ye, Shao, Yi & Zhao (2023), *Toward better practice of covariate adjustment in analyzing randomized clinical trials*, JASA; arXiv:2009.11828 | Variance of the population effect: Theorem 2 eq. (16), robust variance eq. (19), contrast SE (§3.4) | Open (arXiv) | ☑ |
| Laud (2017), *Equal-tailed confidence intervals for comparison of rates*, Pharm. Stat. 16(5) | Corrected score, eq. (3), applied to the regression's binomial moments | Open (accepted manuscript, White Rose eprints 116496) | ☑ (C1.9) |

### C1.14 (stage 3)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Taylor & Letham (2018), *Forecasting at scale*, The American Statistician 72(1) | The engine's model: Fourier seasonality (§3.2, eq. 5–6), maximum a posteriori fit and full posterior inference (§3.4), trend uncertainty and inexact coverage (§3.1.4) | Open (PeerJ Preprints 5:e3190v2, CC BY 4.0; the preprint does not state that it matches the published version) | ☑ |
| Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. | Leaving out annual seasonality with 180 days (§12.1), several seasons for this model (§12.2), intervals too narrow without parameter uncertainty (§9.8); no minimum number of seasons stated anywhere | Open (online) | ☑ |

### C1.16 (stage 3)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Stephens (2017), *False discovery rates: a new deal*, Biostatistics 18(2) | Zero-centred scale mixture of normals, its maximum-likelihood fit, the local false sign rate (eq. 2.1–2.7, §2.2, §3.1) | Open (PubMed Central PMC5379932); read in part, Supplementary Information not read | ☑ |
| Azevedo, Deng, Montiel Olea, Rao & Weyl, *A/B testing with fat tails*, JPE 128(12) (2020) | Student t distribution of true effects fitted by maximum likelihood on 1,450 Bing experiments (§4.4–4.5, Table 2), no fat tails from a nonparametric fit (footnote 27) | Open (working version of August 2019 on the first author's site; not compared with the published version) | ☑ |
| Azevedo, Deng, Montiel Olea & Weyl (2019), AEA Papers and Proceedings 109 | Posterior mean under fat-tailed and normal priors (Figure 1), estimation approaches (§II) | Open (first author's site) | ☑ |
| Goldberg & Johndrow (2017), *A decision theoretic approach to A/B testing*, arXiv:1710.03410 | Student t true lifts at eBay fitted by MCMC, regularisation (eq. 9, §3) | Open (arXiv) | ☑ |
| Gelman (2006), *Prior distributions for variance parameters in hierarchical models*, Bayesian Analysis 1(3) | Uniform prior on the group-level standard deviation, few groups (§3.2, §4.2, §5.1) | Open; read in the 2004 preprint (EconWPA), the published version did not serve | ☑ |
| Veroniki et al. (2016), *Methods to estimate the between-study variance and its uncertainty in meta-analysis*, Res. Synth. Methods 7(1) | Random-effects model, DerSimonian–Laird and its truncation, few studies (§1–§3.2) | Open (PubMed Central PMC4950030); read in part | ☑ |
| Deng (2015), *Objective Bayesian two sample hypothesis testing for online controlled experiments*, WWW '15 Companion | Point mass plus normal prior fitted by EM | Open on the conference archive, but not retrievable (connection dropped); tier 2 via Azevedo et al. (2019) | ☐ |
| Boyd & Vandenberghe (2004), *Convex Optimization*, Cambridge University Press | The fit's solver: Newton's method with equality constraints (§10.2) inside the barrier method, its stopping criterion m/t < ε (§11.3, Algorithm 11.1) | Open (PDF on the authors' site); read §11.3 and the table of contents | ☑ |

### C1.15 (after C1.3)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Gronau, Raj K. N. & Wagenmakers (2021), *Informed Bayesian inference for the A/B test*, Journal of Statistical Software | Fix of C1.15 (1): a zero-centred N(0, 1) prior on the contrast, a prior on the level | Open (arXiv:1905.02068) | ☑ |
| Howard (1998), *The 2 × 2 table: a discussion from a Bayesian viewpoint*, Statistical Science 13(4) | Fix of C1.15 (1): against independent priors on the two rates | Open (publisher) | ☐ |
| Owen (2013), *Monte Carlo theory, methods and examples*, chapter 9 | Fix of C1.15 (2): variance of a self-normalised importance-sampling estimate, eq. (9.9) | Open (author's site) | ☑ |

### C8.1 (stage 3b)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Laud (2017), *Equal-tailed confidence intervals for comparison of rates*, Pharm. Stat. 16(5) | Corrected score for a single rate (Appendix A.4, eq. 3) | Open (accepted manuscript, White Rose eprints 116496) | ☑ (C1.9) |
| Krishnamoorthy & Mathew (2003), JSPI 115 | Lognormal test of one mean (eq. 2.5) | Open (first author's university page) | ☑ (C1.11) |
| Fagerland, Lydersen & Laake (2013), *The McNemar test for binary matched-pairs data: mid-p and asymptotic are better than exact conditional*, BMC Med. Res. Methodol. 13:91 | McNemar's asymptotic, exact conditional and mid-p tests (eq. 1–6), error rates by enumeration (Table 4), examples (Table 6) | Open (PubMed Central PMC3716987) | ☑ |
| Tango (1998), *Equivalence test and confidence interval for the difference in proportions for the paired-sample design*, Stat. Med. 17(8) | Score test and interval for paired rates | Tier 2: the statistic and restricted estimate as stated by Romano et al. (2013), JSM Proceedings, Social Statistics Section, pp. 2709–2718 (open), and the restricted estimate in the statistical analysis plan of NCT05875701, §11.6 (open); equation numbers not verified | ☑ |
| NIST/SEMATECH e-Handbook of Statistical Methods | One-sample t (§1.3.5.2, §7.2.2), paired t (§7.3.1.1), score and exact intervals for a proportion (§7.2.4.1); worked cases | Open (public domain) | ☑ |
| Brown, Cai & DasGupta (2001), *Interval estimation for a binomial proportion*, Stat. Sci. 16(2) | Background on single-rate intervals | Open copies not retrievable (HTTP 403); not used | — |
| Tian (2005), *Inferences on the mean of zero-inflated lognormal data*, Stat. Med. | Per-visitor one-sample mean | No free copy found; C1.11's construction used instead | ☐ |

### C1.10 (after C1.3)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Laud (2017), *Equal-tailed confidence intervals for comparison of rates*, Pharmaceutical Statistics 16(5) | Skewness-corrected score intervals for the difference (Appendix A.1) and the ratio (Appendix A.2) | Open (accepted manuscript, institutional repository) | ☑ (read for C1.9; Appendix A.1, A.2 and Table 2 checked for C1.10) |
| Agresti & Min (2001), *On small-sample confidence intervals for parameters in discrete distributions*, Biometrics 57(3) | Tail method; the Chan–Zhang exact unconditional score interval for the difference and the ratio; hull of a disjoint accepted set; Table 3 | Open (reprint on the first author's site) | ☑ (§1, §5, §6, Table 3 checked) |
| Hawila & Berg (2021), *Exact-corrected confidence interval for risk difference in noninferiority binomial trials*, arXiv:2104.04660 | Exact unconditional p-value, Barnard's conditions, boundary supremum, validity (Theorem 1) | Open (arXiv) | ☑ (§2.1–2.3) |
| Chan & Zhang (1999), Biometrics 55(4) | Origin of the tail-method score interval | Paywalled; attribution only | — |

### C1.8 (now)

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Lan & DeMets (1983), *Discrete sequential boundaries for clinical trials*, Biometrika 70(3) | Error spending | Paywalled; tier 2 via Kim & Tsiatis (2020), Lewis (2023) and Reboussin et al. (1996) | ☐ |
| Armitage, McPherson & Rowe (1969), *Repeated significance tests on accumulating data*, JRSS A 132(2) | Recursion | Paywalled; tier 2 via Kim & Tsiatis (2020) and Reboussin et al. (1996) | ☐ |
| Kim & Tsiatis (2020), *Independent increments in group sequential tests: a review*, SORT 44(2) | Joint distribution, boundary, recursion, spending functions | Open | ☑ |
| Reboussin, DeMets, Kim & Lan (1996), *Programs for computing group sequential boundaries using the Lan-DeMets method*, UW-Madison | Recursion, spending functions, published boundary tables | Open (department site) | ☑ |
| Lewis (2023), *An introduction to group sequential methods: planning and multi-aspect optimization*, arXiv:2303.01040 | Joint distribution, boundary (independent of the other two) | Open | ☑ |

### Stage 3–4: trust and A/B core

| Item | Source | Access |
|---|---|---|
| A6, B2 | Johari, Koomen, Pekelis & Walsh (2022), *Always valid inference*, Operations Research | Open (arXiv) |
| A6, B2 | Howard, Ramdas, McAuliffe & Sekhon (2021), *Time-uniform, nonparametric, nonasymptotic confidence sequences*, Annals of Statistics | Open (arXiv) |
| B1 | Deng, Knoblich & Lu (2018), see above | Open |
| B2 | Waudby-Smith, Arbour, Sinha, Kennedy & Ramdas (2024), *Time-uniform central limit theory and asymptotic confidence sequences*, Annals of Statistics | Open (arXiv) |
| B2 | Lindon, Ham, Tingley & Bojinov (2025), *Anytime-valid inference in linear models and regression-adjusted causal inference* | Open (arXiv) |
| B2 | Gelman et al., *Bayesian Data Analysis*, 3rd ed. (conjugate normal models) | Open (authors' page) |
| B3 | Holm (1979), *A simple sequentially rejective multiple test procedure*, Scand J Stat | Paywalled |
| B3 | Benjamini & Hochberg (1995), *Controlling the false discovery rate*, JRSS B | Paywalled |
| B3 | Wang & Ramdas (2022), *False discovery rate control with e-values*, JRSS B | Open (arXiv) |
| B4 | Kruschke (2018), *Rejecting or accepting parameter values in Bayesian estimation*, AMPPS | Open (check) |
| C2.1 | Dunnett (1955), *A multiple comparison procedure for comparing several treatments with a control*, JASA | Paywalled |
| C2.2 | Bretz, Maurer, Brannath & Posch (2009), *A graphical approach to sequentially rejective multiple test procedures*, Stat Med | Paywalled |
| C2.1 | Ivanchenko & Yamnenko (2026), *Dunnett's and Tukey's procedures under mixed model covariance structures*, arXiv:2610.26115 | Open (arXiv) |
| C2.1 | Tamhane & Dunnett (1999), *Stepwise multiple test procedures with biometric applications*, J Stat Plan Inference | Open (author's copy) |
| C2.2 | Goeman & Solari (2010), *The sequential rejection principle of familywise error control*, Annals of Statistics | Open (arXiv) |
| C2.4 | Imbens & Angrist (1994), *Identification and estimation of local average treatment effects*, Econometrica | Paywalled |
| C2.4 | Angrist, Imbens & Rubin (1996), *Identification of causal effects using instrumental variables*, JASA | Paywalled |
| C2.4, C4.5 | Stock & Yogo (2005), *Testing for weak instruments in linear IV regression* | Open (working paper) |
| C2.5 | Deng & Hu (2015), *Diluted treatment effect estimation for trigger analysis in online controlled experiments*, WSDM | Open (author's copy) |
| C2.4 | Imbens (2014), *Instrumental variables: an econometrician's perspective*, Statistical Science | Open (arXiv) |
| C2.4 | *Inference of sample complier average causal effects in completely randomized experiments* (2023), arXiv:2311.17476 | Open (arXiv) |

### Stage 5: variance reduction

| Item | Source | Access |
|---|---|---|
| B5, C3.1 | Deng, Xu, Kohavi & Walker (2013), *Improving the sensitivity of online controlled experiments by utilizing pre-experiment data*, WSDM | Open (check) |
| C3.1 | Lin (2013), *Agnostic notes on regression adjustments to experimental data*, Annals of Applied Statistics | Open (arXiv) |
| C3.1 | MacKinnon & White (1985), *Some heteroskedasticity-consistent covariance matrix estimators*, J Econometrics | Paywalled |
| C3.2 | Guo et al. (2021), *Machine learning for variance reduction in online experiments*, NeurIPS | Open (arXiv) |
| C3.3, C4.6 | Chernozhukov et al. (2018), *Double/debiased machine learning for treatment and structural parameters*, Econometrics Journal | Open (arXiv) |
| C3.3, C4.6 | Robins, Rotnitzky & Zhao (1994), *Estimation of regression coefficients when some regressors are not always observed*, JASA | Paywalled |

### Stage 6–7: looks, data quality and A/B breadth

| Item | Source | Access |
|---|---|---|
| A7 | Wilson (1927), *Probable inference, the law of succession, and statistical inference*, JASA | Paywalled |
| B6 | Cochran (1954), *The combination of estimates from different experiments*, Biometrics | Paywalled |
| B10 | Eldridge, Ashby & Kerry (2006), *Sample size for cluster randomized trials: effect of coefficient of variation of cluster size*, Int J Epidemiol | Open (check) |
| C2.3 | Schuirmann (1987), *A comparison of the two one-sided tests procedure and the power approach*, J Pharmacokinet Biopharm | Paywalled |
| C2.6 | Lee (2009), *Training, wages, and sample selection: estimating sharp bounds on treatment effects*, Rev Econ Stud | Open (working paper) |
| C2.8 | Grünwald, de Heide & Koolen (2024), *Safe testing*, JRSS B | Open (arXiv) |
| C2.9 | Kaplan & Meier (1958), *Nonparametric estimation from incomplete observations*, JASA | Paywalled |
| C2.9 | Cox (1972), *Regression models and life-tables*, JRSS B | Paywalled |
| C2.9 | Lin & Wei (1989), *The robust inference for the Cox proportional hazards model*, JASA | Paywalled |
| C2.9 | Royston & Parmar (2013), *Restricted mean survival time*, BMC Med Res Methodol | Open |
| C2.10 | McCullagh (1980), *Regression models for ordinal data*, JRSS B | Paywalled |
| C2.10 | Brant (1990), *Assessing proportionality in the proportional odds model*, Biometrics | Paywalled |
| C2.12 | Bell & McCaffrey (2002), *Bias reduction in standard errors for linear regression with multi-stage samples*, Survey Methodology | Open |
| C2.12 | Pustejovsky & Tipton (2018), *Small-sample methods for cluster-robust variance estimation*, JBES | Open (arXiv) |
| C2.12 | Bojinov, Simchi-Levi & Zhao (2023), *Design and analysis of switchback experiments*, Management Science | Open (arXiv) |

### Stage 8: quasi-experimental designs and sensitivity

| Item | Source | Access |
|---|---|---|
| C4.1 | Callaway & Sant'Anna (2021), *Difference-in-differences with multiple time periods*, J Econometrics | Open (arXiv) |
| C4.1 | Sun & Abraham (2021), *Estimating dynamic treatment effects in event studies with heterogeneous treatment effects*, J Econometrics | Open (arXiv) |
| C4.1 | Borusyak, Jaravel & Spiess (2024), *Revisiting event-study designs*, Rev Econ Stud | Open (arXiv) |
| C4.1 | Goodman-Bacon (2021), *Difference-in-differences with variation in treatment timing*, J Econometrics | Open (working paper) |
| C4.1 | de Chaisemartin & D'Haultfœuille (2020), *Two-way fixed effects estimators with heterogeneous treatment effects*, AER | Open (arXiv) |
| C4.1 | Rambachan & Roth (2023), *A more credible approach to parallel trends*, Rev Econ Stud | Open (authors' page) |
| C4.2 | Abadie, Diamond & Hainmueller (2010), *Synthetic control methods for comparative case studies*, JASA | Open (working paper) |
| C4.2 | Ben-Michael, Feller & Rothstein (2021), *The augmented synthetic control method*, JASA | Open (arXiv) |
| C4.2 | Arkhangelsky et al. (2021), *Synthetic difference-in-differences*, AER | Open (arXiv) |
| C4.2 | Chernozhukov, Wüthrich & Zhu (2021), *An exact and robust conformal inference method for counterfactual and synthetic controls*, JASA | Open (arXiv) |
| C4.3 | Brodersen et al. (2015), *Inferring causal impact using Bayesian structural time-series models*, Annals of Applied Statistics | Open |
| C4.3 | Durbin & Koopman, *Time Series Analysis by State Space Methods*, 2nd ed. | Book |
| C4.4 | Calonico, Cattaneo & Titiunik (2014), *Robust nonparametric confidence intervals for regression-discontinuity designs*, Econometrica | Paywalled (check for an open copy) |
| C4.4 | Cattaneo, Jansson & Ma (2020), *Simple local polynomial density estimators*, JASA | Open (arXiv) |
| C4.5 | Anderson & Rubin (1949), *Estimation of the parameters of a single equation in a complete system of stochastic equations*, Ann Math Stat | Open |
| C4.6 | Rosenbaum & Rubin (1983), *The central role of the propensity score*, Biometrika | Paywalled |
| C4.6 | Crump, Hotz, Imbens & Mitnik (2009), *Dealing with limited overlap*, Biometrika | Open (working paper) |
| C4.6 | Hainmueller (2012), *Entropy balancing for causal effects*, Political Analysis | Paywalled (check for an open copy) |
| C4.6 | Imai & Ratkovic (2014), *Covariate balancing propensity score*, JRSS B | Paywalled (check for an open copy) |
| C6.1 | Cinelli & Hazlett (2020), *Making sense of sensitivity*, JRSS B | Open (authors' page) |
| C6.2 | VanderWeele & Ding (2017), *Sensitivity analysis in observational research: introducing the E-value*, Ann Intern Med | Paywalled (check for an open copy) |
| C6.3 | Rosenbaum, *Observational Studies*, 2nd ed. | Book |
| C6.4 | Lipsitch, Tchetgen Tchetgen & Cohen (2010), *Negative controls*, Epidemiology | Open (check) |

### Stage 9: heterogeneous effects and policy

| Item | Source | Access |
|---|---|---|
| C5.1 | Künzel, Sekhon, Bickel & Yu (2019), *Metalearners for estimating heterogeneous treatment effects*, PNAS | Open |
| C5.1 | Nie & Wager (2021), *Quasi-oracle estimation of heterogeneous treatment effects*, Biometrika | Open (arXiv) |
| C5.1 | Kennedy (2023), *Towards optimal doubly robust estimation of heterogeneous causal effects*, EJS | Open |
| C5.1 | Wager & Athey (2018), *Estimation and inference of heterogeneous treatment effects using random forests*, JASA | Open (arXiv) |
| C5.1 | Athey, Tibshirani & Wager (2019), *Generalized random forests*, Annals of Statistics | Open (arXiv) |
| C5.2 | Chernozhukov, Demirer, Duflo & Fernández-Val, *Generic machine learning inference on heterogeneous treatment effects in randomized experiments* | Open (arXiv) |
| C5.2 | Yadlowsky et al., *Evaluating treatment prioritization rules via rank-weighted average treatment effects* | Open (arXiv) |
| C5.3 | Gelman et al., *Bayesian Data Analysis*, see above | Open |
| C5.4 | Athey & Wager (2021), *Policy learning with observational data*, Econometrica | Open (arXiv) |
| C5.5 | Lei & Candès (2021), *Conformal inference of counterfactuals and individual treatment effects*, JRSS B | Open (arXiv) |

### Stage 10: learning across experiments

| Item | Source | Access |
|---|---|---|
| C7.1 | DerSimonian & Laird (1986), *Meta-analysis in clinical trials*, Controlled Clinical Trials | Paywalled (check for an open copy) |
| C7.1 | Hartung & Knapp (2001), *A refined method for the meta-analysis of controlled clinical trials with binary outcome*, Stat Med | Paywalled |
| C7.1 | IntHout, Ioannidis & Borm (2014), *The Hartung-Knapp-Sidik-Jonkman method for random effects meta-analysis*, BMC Med Res Methodol | Open |
| C7.2 | Efron (2011), *Tweedie's formula and selection bias*, JASA | Open (author's page) |
| C7.2 | Andrews, Kitagawa & McCloskey (2024), *Inference on winners*, QJE | Open (arXiv) |
| C7.4 | Athey, Chetty, Imbens & Kang, *The surrogate index* | Open (working paper) |

## 11. Maintainer to-do

Actions only the maintainer can take. Tick them off here; the item they unblock is in brackets.

- [ ] Optional, any time: check whether free online reading (a registered publisher or archive
      account, or a public-library subscription) gives access to Fieller (1954) and Katz et al.
      (1978). Either one read in full moves its part of C1.5 to tier 1. [C1.5]
- [ ] At the start of each stage, look for free copies of the [reading list](#reading-list) rows
      marked Paywalled before their derivation notes are written.

## 12. Progress log { #progress-log }

One row per PR, newest first.

| Date | Branch | Items | What changed |
|---|---|---|---|
| 2026-12-30 | `feat/unit-check-from-counts` | A8 (from counts) | `check_unit_counts()` finds units in several variants from the number of units per combination (`VariantsSeen`), which any warehouse can supply. `DataEngine.extract_variants_seen` (`foe/data/sql/experiments/units.py`) supplies it for GA4 in one scan of its own. Next: `aa_check()`. |
| 2026-12-30 | `contract/validate-only` | A7 (`validate_only`), A8 (`check_units`), design note | `analyze(validate_only=True)` returns `AnalysisValidation`: the SRM check, plan check, settings, the flags on data, design and plan, and `passed`. The analysis runs and its outcomes are left out, so the call raises exactly when the analysis would (`foe/analysis/validation.py`). Design note for the rest of A7 and A8, decided: one `aa_check()` for live A/A tests and pre-period data, `check_units()`, and a query on the variants each user saw. Measured for it: 2,000 reassignments of one dataset give a mean rate within 0.8 points of Welch's true false-positive rate in 18 designs, and 22.7% where orders are tested as independent users. `check_units()` (`foe/analysis/units.py`): units per combination of variants, repeated units, rows without an id, and a test of missing outcomes that is exact when few are missing (the chi-square test reached 3.9% at a nominal 1%). Next: the check from counts with the GA4 query, then `aa_check()`. |
| 2026-12-29 | `contract/continuous-primary-sequential` | A12 (package 3) | `analyze(values=...)` for `sequential` and `group_sequential`: `SequentialDataPoint` gets optional `sum`, `sum_sq` and `negative_units`, and the comparisons are the engines' `SequentialMeanTrajectory` and `GroupSequentialMeanTrajectory`, unchanged. The recommendation, gate, ROPE and plan read them. The argument checks moved from `facade.py` to `foe/analysis/inputs.py`. Corrected in the documentation: equal arms alone do not keep the level of the sequential tests of a mean (7.6% and 10.6% at a nominal 5% when one arm has the heavier lognormal tail). Fixed: no relative effect from a group-sequential result whose control mean is not positive. A12 is complete. Next: A7. |
| 2026-12-29 | `contract/continuous-primary-analyze` | A12 (package 2) | `analyze(values=...)`: a mean per visitor as the primary for `fixed` and `bayesian` (`foe/analysis/means.py`), with `ArmValues`, `ArmSummary.total` / `mean`, `AnalysisResult.metric_kind`, `AnalysisPlan.metric_kind` and `route` in both options. The recommendation, sensitivity verdicts, ROPE, gate and guardrails read a mean's own comparison. Seven results and a plan saved by 3.9.0 load, recompute to the same numbers and keep the hash. Next: package 3, the sequential methods. |
| 2026-12-29 | `contract/continuous-primary` | A12 (note, package 1) | Design note: a mean per visitor as the primary of `analyze()`, from sums per arm, with `conversions` as the buyers so that no required field changes. Measured for the fixed test (41 cells, 2,000 replicates): on lognormal spend Welch's test rejects up to 12.4% with equal means and the lognormal test at most 5.6%; used unconditionally the lognormal test reaches 100% on gamma spend of different shapes; C1.11's checked rule avoids both. Work package 1: `ContinuousMetricEngine.mean_test_from_sums` (`foe/continuous/mean_test.py`; `MeanSums`, `MeanTestResult`, `RouteReason`), the arm statistics moved from the Bayesian model to `foe/continuous/arm_stats.py` with unchanged results. Calibration `test_mean_test_rates` (36 designs, 13 cells recorded as known limits of Welch's test), R notebook 31 (1,645 checks). Next: work package 2. |
| 2026-12-29 | `release/3.9.0` | Release | Version 3.9.0: metric roles and corrections (B3), the ROPE (B4), Dunnett's test (C2.1), the serial gate (C2.2), the effect on exposed users (C2.4), triggered analysis (C2.5), regression adjustment with several covariates (B5/C3.1) and each challenger's mean against the control's on every route (C1.21). A minor release: no export, schema field or enum value removed, nine results and a plan saved by 3.8.0 load unchanged and the plan keeps its hash, `schema_version` unchanged. Changelog built from nine fragments with a summary; version 3.9.0 in pyproject and `foe/core/version.py`; README pins v3.9.0. The downstream consumer's tests pass against this tree except one of 236, which expects `interval_method` "delta" where the business case now takes Welch's interval (C1.21). Next: A12's design note. |
| 2026-12-28 | `fix/mean-comparisons-every-route` | C1.21, stage plan | `mean_comparisons` on every route that tests means (`foe/continuous/comparisons.py`: `method` "welch", "pooled", "gamma" next to "lognormal" and "delta") and `MeanComparison.p_value` on every row; `analyze()` reads each challenger's own p-value, and refuses a relative effect on a control mean that is not positive. Calibration `test_mean_comparison_rates` (24 designs with one challenger and 12 with three, about 17 s): interval tails at most 2.8% with equal arms (nominal 2.5%), up to 3.8% with a quarter of the control; Holm over three challengers at most 5.3%. R notebook 30: 1,275 checks. Stage 4b added: 3.9.0, then a continuous primary (A12, new), A7 and A8 before the rest of stage 5. Next: release 3.9.0, then A12's design note. |
| 2026-12-28 | `methods/regression-adjustment` | B5, C3.1 | Regression adjustment with several covariates: `run_lin_adjustment(df, y, [covariates], missing="indicator")`, HC3 plus the covariate means' variance g′Sg, the binary score generalised to a covariate matrix (`binary_arm`, `lin_score_variance`), the missingness-indicator method by default (`missing="drop"` keeps the earlier rows), `LinAdjustmentRow.covariates`, `variance_ratio`, `covariate_imbalance_p_value`; gating flags `covariate_imbalance` (pooled-covariance Mahalanobis, χ² with rank·k degrees of freedom, 0.001) and `covariate_leakage_suspected`, diagnostic `many_covariates`. An arm fit exactly keeps its nan results instead of being refused (§13). Calibration `test_adjustment_rates` (14 designs, about 70 s on 8 processes, one BLAS thread per worker): non-coverage 2.6–5.15%, binary score size 2.85–3.55%, imbalance size 0–0.3% at 0.1%; reference `variance_ratio` 0.21–0.32 continuous, 1.10–1.13 binary at 1% (C3.1b). R notebook 29: 882 checks; notebook 17 rerun unchanged (291). Next: C3.1b. |
| 2026-12-27 | `methods/regression-adjustment` | B5, C3.1 | [Derivation note](derivations/regression-adjustment.md): Lin's interacted estimator with several covariates, HC3 with the covariate mean's variance (b_j − b_0)′S(b_j − b_0); the missingness-indicator method for missing covariate values; `covariate_imbalance` by the Mahalanobis distance with the pooled covariance (χ² with pk degrees of freedom, 0.001); `covariate_leakage_suspected`; a prediction column (CUPAC) as one more covariate, cross-fitting left to C3.2. Sources read: Lei & Ding (arXiv:1806.07585), Zhao & Ding (arXiv:2108.00152), Deng et al. (2013) in full, Morgan & Rubin (arXiv:1207.5625); MacKinnon & White at tier 2. Prototype: HC0 reaches 12.2% and HC2 5.3% where HC3 stays at or below 5.8%; the pooled-covariance imbalance check holds 0.03–0.14% at 0.1% (per-arm covariances 2.7%); the binary score test generalises and holds its level, but with skewed or strongly predictive covariates it is conservative (1.5–2.4% at 5%) and less powerful than no adjustment, as is the shipped single-covariate test with one skewed covariate (2.0–2.4%). Decisions 1–10 made, the lead option in each (§12). |
| 2026-12-27 | `methods/triggered` | C2.5 | Triggered analysis reported site-wide: the primary runs on the triggered counts and `analyze(dilution=Dilution(...))` takes the assigned ones → `AnalysisResult.dilution` (`DilutedEffect`: share triggered per arm, the chi-square imbalance test at 0.01, one `DilutedEstimate` per challenger with the site-wide estimate D_Tr · r, r pooled over the pair, its delta-method `se` and `ci`, the relative estimate with a Fieller interval, and the untriggered users' two-sided score test). The SRM check runs on the assigned counts. New gating flag `trigger_imbalance`, diagnostic `trigger_complement_effect`; `AnalysisPlan.trigger`; fixed and exact primaries only. Calibration `test_trigger_rates` (14 designs, about 13 s): non-coverage 4.20–5.90% absolute and 4.20–5.87% relative, imbalance size 0.83–1.25% at 1%, complement size 4.15–6.10% (the highest cells 4.86% and 5.01% on 40,000 new experiments); a 1-point trigger shift is caught in 45% (20,000 an arm) and 100% (200,000) of experiments. R notebook 28: 2,057 checks. Stage 4 complete; next: stage 5 (B5/C3.1). |
| 2026-12-27 | `methods/exposure` | C2.4 | The effect on the users who received the change: `analyze(exposure=Exposure(...))` → `AnalysisResult.complier_effect` (`ComplierEffect`, one `ComplierEstimate` per challenger: the Wald estimate, the inverted (Anderson–Rubin) set via `fieller_interval`, the relative effect from the compliers' rates, `complier_share`, `first_stage_f`, `wald_se`, the comparison's p-value), `AnalysisPlan.exposure`, the diagnostic flag `weak_instrument`; fixed and exact primaries only. Estimate and `wald_se` equal two-stage least squares with the HC0 sandwich. A challenger less exposed than the control by chance is reported, not refused. Calibration `test_compliance_rates` (24 designs, about 25 s): non-coverage 1.0–6.05% absolute (the 6.05% cell 5.04% on 40,000 new experiments) and 1.05–5.8% relative. R notebook 27: 1,800 checks. Next: C2.5. |
| 2026-12-27 | `methods/exposure` | C2.4, C2.5 | [Derivation note](derivations/exposure.md): the complier average causal effect from assignment as the instrument (Wald estimator; interval by inverting the test on the adjusted outcome Y − bW, which is Fieller's set and reuses `fieller_interval`; the test of no effect is the ITT test), the relative effect among the exposed from the complier means, `weak_instrument` when the set is unbounded; the triggered analysis on a counterfactually logged trigger, the site-wide effect by Deng & Hu's formula (1) with a delta-method variance, the gating `trigger_imbalance` check (chi-square of trigger rates across arms at 0.01) and the trigger-complement test. Decisions 1–13 made, the lead option in each (§12). Sources read: Imbens (arXiv:1410.0163) §4.2–§4.5, §5.2–§5.3, §7.5; arXiv:2311.17476 §2–§3.2 (tier 2 for Imbens & Angrist 1994 and Angrist, Imbens & Rubin 1996); Deng & Hu (2015) in full; Stock & Yogo (2005) could not be read, so no decision rests on F > 10. Prototype: the inverted set covers 94.7–95.4% with a strong first stage and conservatively (up to 99%) with a weak one; Wald's decision on τ = 0 disagrees with the ITT test in 3.5–4.0% of weak-first-stage null experiments; the diluted estimate covers 94.8–95.4% with 0.19–0.86 of the all-up ITT's standard error at trigger rates 2–60%; the imbalance check holds 1% and catches a 1-point trigger shift in 46% (20,000 an arm) to 100% (200,000) of experiments, where the triggered test reaches 6.1–17.4% false positives. |
| 2026-12-27 | `methods/metric-gate` | C2.2 | The serial gate from the primary to the secondaries: `analyze(..., metric_gate="serial")` or `"none"`, `MetricGate`, `AnalysisPlan.metric_gate` (pruned when unset), `AnalysisSettings.metric_gate`, `SecondaryMetric.gated`. Serial by default, none by default for a Bayesian primary (serial refused with it). The gate opens when every challenger's primary rejects (fixed and exact: `is_significant`; mixture sequential: any `winner` or `significant_loss` look; group-sequential: any `significant` look); a closed gate keeps the adjusted p-values and makes no secondary significant; guardrails and ROPE statuses are not gated. The pre-test planner moves to Dunnett's level for conversion metrics with three or more variants (`get_z_alpha` gains `allocation` and `correction`); continuous planning stays at Bonferroni's. Calibration `test_metric_gate_rates`: familywise error over primary and three secondaries 3.5–5.45% gated, 7.95–9.3% ungated under the null; secondary power 88.5/83–84/75% gated against 89.6/87/85% ungated at 1/2/4 challengers. R notebook 25 gains part H (720 checks, 12,979 in all); notebook 05 re-run with Dunnett's level computed in R (121 checks). Next: C2.4. |
| 2026-12-27 | `methods/multiplicity` | C2.1 | Dunnett's single-step test across challengers for the fixed-horizon score test, Lin's adjustment and decision risk: `foe.stats.dunnett` (critical value from the one-dimensional coverage integral by adaptive Gauss–Legendre in NumPy and `brentq`, the correlation from the arm sizes), `apply_dunnett` in `foe.frequentist`, `Correction.DUNNETT`, `alpha_per_comparison` = 2Φ(−c) (Φ(−c) one-sided); the exact and group-sequential tests keep Šidák, the mixture sequential test and the continuous engine Bonferroni. Calibration `test_dunnett_rates`: the score test's familywise error at most 5.12% at 5% over 20 designs (Šidák 3.9–4.9%); the fixed-horizon and Lin modules moved to Dunnett's level with unchanged results. R notebook 26: 954 checks; notebooks 01, 11, 13, 14, 17 and 25 re-run with Dunnett's level computed in R. Next: C2.2. |
| 2026-12-27 | `methods/multiplicity` | C2.1, C2.2 | [Derivation note](derivations/multiplicity.md): Dunnett's single-step test across arms (critical value from a one-dimensional integral with the correlation from the arm sizes, as a per-comparison level so every consumer works unchanged) for the score test, Lin's adjustment, decision risk and power planning; the serial gate from the primary to the secondaries; C2.3 closed as covered by B4. Decisions 1–14 made, the lead option in each (§12). Sources read: Ivanchenko & Yamnenko (arXiv:2610.26115) eqs. (1)–(14) and Tables 1 and 3; Tamhane & Dunnett (1999) §3–§4; Finner, Tang, Cui & Hsu (Handbook chapter draft) §1.3.3; Goeman & Solari (arXiv:1211.3313) Theorem 1 and §6; Zhan et al. (arXiv:1908.10262) Algorithm 1; Spiers et al. (arXiv:2609.19994) §2.2 (tier 2 for Dunnett 1955 and Bretz et al. 2009). Prototype: critical values match the published tables to three decimals; Dunnett gains 0.7–2.3 points of power over Šidák at k = 2–10; the score test's FWER at Dunnett's level 4.2–5.6% over 10,000 experiments a design, the two highest 4.9% and 4.8% on rechecks with 40,000; the serial gate holds the FWER over primary and three secondaries at 5.0–5.2% against 8.3–9.7% ungated. |
| 2026-12-24 | `methods/metric-roles` | B3, B4 | [Derivation note](derivations/metric-roles-rope.md): metric roles and direction, corrections across metrics (Holm, BH, BY, e-BH), guardrails as non-inferiority tests with three outcomes, and the region of practical equivalence; decisions 1–13 made, the lead option in each (§12). Sources read: Wang & Ramdas (2022, arXiv:2009.02824 v5) §1–§5 (tier 1); Kruschke (2018) (tier 1); Blanchard & Roquain (2008, arXiv:0802.1406), Bartroff & Lai (arXiv:1107.1919), Goeman & Solari (2010, arXiv:1211.3313) and Li et al. (2023, arXiv:2306.06698) for Holm, BH, BY and the intersection-union test (tier 2); Etz et al. (2024 draft) on the HDI. Prototype: Holm and BH within 5% over five correlated metrics (Gaussian, mixed signs, and user-level data), BY at about 2%; three conversion guardrails at their margin all non-inferior in at most 0.01%; ROPE statuses at the ROPE's edge at most 2.6% at a nominal 2.5%, and `inside` needing about 10⁶ visitors an arm for a ±2–5% relative ROPE on a 3% rate. |
| 2026-12-24 | `release/3.8.0` | Release | Version 3.8.0: always-valid and repeated p-values and intervals in the sequential tests (C1.17), sequential and group-sequential tests of means and ratio metrics with regression adjustment, and the Bayesian model for means (B2), plus the fixes for `DataEngine` without a project and the group-sequential boundary at very early looks. A minor release: no public name removed, `schema_version` unchanged. Changelog built from four fragments with a summary; version 3.8.0 in pyproject and `foe/core/version.py`; README pins v3.8.0; B2 marked done in stage 4 (§8). The downstream consumer's tests (pinned after 3.7.0) pass against this tree, 207 of 207. Next: B3 + B4. |
| 2026-12-24 | `feat/metric-roles` | B3 | Secondary and guardrail metrics in `analyze()`: results of any engine read into `MetricEffect`s, the secondaries corrected as one family over metrics and challengers (Holm by default; BH, BY, e-BH or none), guardrails judged by their interval against a margin with three outcomes and no correction among them, metric direction, plan fields `metrics` and `metric_correction`, and the strict guardrail rule in the recommendation (`rule_version` "4"). Calibration: Holm at most 5.1% and BH at most 5.2% familywise or false discovery rate over five correlated metrics, BY at most 2.3%; a guardrail at its margin `non_inferior` in at most 2.7% at 2.5%; `ship` with a guardrail at its margin 2.5%. R notebook 25: 11,029 checks. Next: B4. |
| 2026-12-24 | `feat/rope` | B4 | Region of practical equivalence: `analyze(rope=...)` places each challenger's interval against [low, high] (`above_rope`, `below_rope`, `inside`, `inconclusive`) for every method, a secondary's ROPE in its spec, `AnalysisPlan.rope` (a ROPE added after the plan is `options_changed`), the Bayesian equal-tailed posterior intervals (`ci_diff`, `ci_relative`, `ci_tail`), and decision 11 in the recommendation within `rule_version` "4" (B3 and B4 are released together). Calibration at the ROPE's edges, 2,000 experiments a cell: `inside` and `above_rope` or `below_rope` at most 2.9% at 2.5% (fixed), 2.7% (group-sequential), 0.6% at 5% (mixture sequential) and 5.7% at 5% (Bayesian, default lift prior). R notebook 25 parts F and G: 1,230 new checks, the Bayesian interval's ends against exact posterior quantiles. Next: C2.1. |
| 2026-12-24 | `feat/rope` | A11 | New item A11 from issue #46: typed inputs and outputs for the engines A4a did not cover (pre-test planners, SRM thresholds, the frequentist and continuous helpers that return dicts, interaction and behavioral inputs, typed looks on the sequential engines, Bayesian projections and charts), in five parts; `DataEngine` out of scope. Added to §8 as stage 6b. Already done from the issue: trajectories as typed records and the SRM check and segment rows (A4a), typed looks for conversions through `analyze()` (A4b). |
| 2026-12-24 | `methods/bayesian-means` | B2 (c) | The Bayesian model for means ([note](derivations/sequential-means.md) §6, status); B2 complete. `BayesianEngine.run_mean_analysis` (rows, per visitor or per transaction) and `run_mean_analysis_from_sums` (per arm `units`, `positive_units`, `negative_units`, `sum`, `sum_sq` and the four power sums of the positive values' logs) return `BayesianResult` per challenger with the new field `route`: the hurdle model on the logs (Beta share of buyers times the lognormal mean, Normal-Inverse-χ² on the logs) when every arm passes C1.11's lognormality check, else the normal model on the values. Reference prior by default, `NormalInverseGammaPrior` with an explicit `route`, the lift priors as importance weights (a draw with a mean at or below 0 gets weight 0). New module `foe/bayesian/means.py`, `dagostino_k2` in `foe/stats/goodness_of_fit.py` (K² from moments, equal to scipy's `normaltest`), `MeanRoute`, `MeanPriorSettings`, settings `route` and `mean_prior`; schemas regenerated (76). Calibration module `test_bayesian_means` (105 tests, 4,000 experiments a cell, about 2 minutes on 4 processes): each side of P(beat control) 2.5–5.8% on lognormal cells with the route chosen (the model on the values forced: up to 19.7%, reference rows), Lomax with a 1:4 split 7.0–9.7% on one side (1 strict expected failure, 5 near the tolerance); reliability under the world's lift prior within 2.3 standard errors in every bin. Unit tests `tests/test_bayesian_mean_analysis.py` (21); R notebook 24 part F (103 checks, 973 in all; the README total now also counts part E). Fragment `means-sequential-bayesian.added.md` extended. |
| 2026-12-24 | `methods/sequential-adjusted` | B2 (b) | Regression adjustment in the sequential tests of means ([note](derivations/sequential-means.md) §5, status). Both `process_mean_trajectory` methods take a pre-period covariate as three more cumulative sums per arm (`sum_covariate`, `sum_covariate_sq`, `sum_covariate_cross`) and test Lin's interacted estimate: each arm's slope, its fitted mean at the covariate mean of both arms, the residual variances plus the population term (β̂_var − β̂_ctrl)² P with C1.13's P; Fieller's relative interval with the arms' covariance β̂_var β̂_ctrl P. Primitive `foe/stats/adjusted_mean.py` (`adjusted_means`); `MetricKind.ADJUSTED_MEAN`; the covariate sums on `SequentialMeanLook` and `GroupSequentialMeanLook`; a ratio with a covariate, or some covariate columns without the others, is refused. Schemas regenerated. Calibration module `test_sequential_adjusted` (125 tests, 10,000 trajectories a design, about 3.5 minutes on 4 processes): the cells of §7.4, the slope-change null and interval coverage at a 10% lift; mSPRT at most 0.8%, group-sequential 3.7–5.3% with equal arms; adjusted and unadjusted rates on the same draws within 0.55 points; 20 strict expected failures, all group-sequential with a quarter of the visitors in the challenger (unadjusted 5.5–10.2% on the same draws). Unit tests in `tests/test_sequential_means.py` (12 new); R notebook 24 part E (274 new checks, 870 in all). Fragment `means-sequential-bayesian.added.md` extended. |
| 2026-12-24 | `methods/sequential-means` | B2 (a) | Implemented the sequential tests of means and ratio metrics ([note](derivations/sequential-means.md), status and §12; decisions 9–12 recorded as made). `SequentialEngine.process_mean_trajectory` and `GSDEngine.process_mean_trajectory` take cumulative sums (`units`, `sum`, `sum_sq`; for a ratio also the denominator sums) and plug in Welch's or the delta-method variance at every look; the mSPRT's always-valid interval in closed form (`mixture_intervals_plugin`), the group-sequential repeated intervals for the difference and, by Fieller, the relative lift. New models `SequentialMeanLook`, `SequentialMeanTrajectory`, `GroupSequentialMeanLook`, `GroupSequentialMeanTrajectory`, enum `MetricKind`, settings `mde` and `metric_kind`; schemas regenerated. Frame helpers moved to `foe/sequential/frames.py`; per-arm estimates over arrays in `foe/stats/ratio_metric.py` (`ratio_estimates`). Two group-sequential fixes: the first look's boundary from the upper-tail quantile (7.6759 for 7.6761 at a spend of 10⁻¹⁴), and a boundary of 0 when a last look at α = 1 cannot spend its increment, which made the repeated p-value fail on some designs. Calibration modules `test_msprt_means` (289 tests), `test_gsd_means` (145) and `test_sequential_ratio` (229), 10,000 trajectories a design, each about 2 minutes on 4 processes: the note's rates within Monte Carlo error; 58 strict expected failures. Unit tests `tests/test_sequential_means.py` (26); R notebook 24 (596 checks, about 20 s), notebook 09 re-run (227). Fragments `means-sequential-bayesian.added.md`, `gsd-early-boundary-precision.fixed.md`. |
| 2026-12-23 | `perf/always-valid-interval` | C1.17, A2 | The mSPRT's always-valid interval is searched for every look of a trajectory at once (vectorised bisection to 10⁻¹⁴, the bracket's inner end reported) instead of two scalar root searches per look, which took 89% of an analysis. An analysis with three challengers and 14 looks takes 40 ms instead of 120 ms; the intervals agree with the old ones to 4·10⁻¹⁴. The recommendation's mSPRT calibration module takes 2½ minutes on 4 processes; CI took 8.6–18.4 minutes. Its cost table updated to the measured times. |
| 2026-12-23 | `methods/sequential-continuous` | B2 | [Derivation note](derivations/sequential-means.md): sequential tests of means and ratio metrics, regression adjustment in them, and a Bayesian model for means; decisions 1–8 made, 9–12 open (§12). Sources read: Waudby-Smith et al. (2024, arXiv:2103.06476) Definition 2.1, Theorem 2.2 with eq. (8), Corollary 3.4, Theorem 3.1, Propositions 2.9 and 3.5; Lindon et al. (2025, arXiv:2210.08589) Theorems 5.4 and 5.5, eq. (23), Lemmas 6.1 and 6.2, §7; Johari, Pekelis & Walsh (arXiv:1512.04922) eq. (7) and §6.1; Gelman et al., *Bayesian data analysis*, 3rd ed., §3.2–3.3, eqs. (3.3), (3.5)–(3.7) (all tier 1). The mSPRT with a plug-in variance is shown to be the Gaussian-mixture asymptotic confidence sequence, and the reference-prior hurdle model to give the lognormal test's generalized variable. Prototype: false positives with daily looks on 240 per-visitor revenue cells, 48 ratio-metric cells and 48 regression-adjustment cells; remedies tried (a minimum of buyers per arm, the asymptotic t boundary, Student's t at Welch's degrees of freedom, information from the estimated variance); the Bayesian model's two routes under the null and its reliability under small true lifts. Stage 3 marked done in §8. |
| 2026-12-23 | `test/recommendation-sequential-split` | A2, C1.3 | The recommendation's sequential calibration module split again, each method on its own CI runner: `test_recommendation_sequential.py` (mixture sequential, 16 tests) and `test_recommendation_group_sequential.py` (group-sequential, 16 tests); shared code stays in `tests/calibration/_recommendation.py`. Cell ids, seeds and the report are unchanged (36 rows identical). Needed for C1.17, whose always-valid interval and repeated p-value make each sequential analysis 5 to 15 times slower: on its CI run the one module took 18.2 minutes, against at most 6.3 for any other. Test-only. |
| 2026-12-23 | `methods/sequential-p-values-impl` | C1.17 | Implemented per the [derivation note](derivations/sequential-p-values.md) §10: `SequentialLook` gains `always_valid_p_value`, `ci_diff_low` and `ci_diff_high`; `GroupSequentialLook` the repeated interval (`ci_diff_low`, `ci_diff_high`, `ci_relative_low`, `ci_relative_high`) and `GroupSequentialTrajectory` the `repeated_p_value`, all optional. `EvidenceKind` gains `always_valid_p_value` and `repeated_p_value`; the recommendation cites them with the intervals, actions unchanged. Calibration modules `test_msprt` and `test_gsd` extended (p-value levels 0.001–0.2, simultaneous coverage, agreement with the engine); R notebooks 06 and 09 re-run (309 and 227 checks). An `added` fragment. |
| 2026-12-23 | `release/3.7.0` | Release | Version 3.7.0: ratio metrics with the delta method (B1) and the flag `orders_not_clustered` (diagnostic; its action text says not to read the p-values with repeat buyers), the lift prior from past experiments with its posterior draws under prior-data conflict (C1.16, C1.20), the plan held under a switched method (C1.19, rule version "3"), forecasts after C1.14 and C1.18, one-sample and paired tests (C8.1), the tail sample size, and the scaled least squares. A minor release: no public name removed, `schema_version` unchanged. Changelog built from eight fragments with a summary; version 3.7.0 in pyproject and `foe/core/version.py`; README pins v3.7.0. The downstream consumer's tests (main at the 3.6.0 pin) pass against this tree, 130 of 130; its seasonal forecast now takes about 2 s on 60 days and 6 s on 400 (0.1 and 0.3 s with `interval_method="map"`). Next: C1.17. |
| 2026-12-22 | `methods/always-valid-p-values` | C1.17 | [Derivation note](derivations/sequential-p-values.md), decisions in §10 (the lead options; confidence intervals added to the scope). Sources read: Johari, Pekelis & Walsh (arXiv:1512.04922 v3), Definition 1, Theorem 1, eq. (7)–(9), §6.1, §7.3 (tier 1); the repeated p-value of Jennison & Turnbull (2000) checked via Zhao et al. (2023, arXiv:2311.15498) eq. (1) and Kluge & Brannath (2026, arXiv:2605.12103) §2 (tier 2). Repeated confidence intervals checked via Robertson et al. (2024, arXiv:2411.08495) §3.2, §4.2.1 and Holmes & Walker (2026, arXiv:2602.13872) §S12 (tier 2). Prototype: the p-values' validity at five levels on the mSPRT and group-sequential calibration grids; the intervals' simultaneous coverage and agreement with the tests; cost of the repeated p-value per look and per challenger. |
| 2026-12-22 | `methods/lift-prior-conflict-draws-impl` | C1.20 | Implemented per the [derivation note](derivations/lift-prior-conflict-draws.md) §10: under a `MixtureLiftPrior` the draws come from a Laplace mixture over the prior's component combinations with a defensive share of 0.1 of the Beta posteriors, challengers in a canonical order. New calibration module `test_lift_prior_conflict` (54 cells, 1,080 experiments against exact quadrature, largest error 3.2 standard errors); the C1.16 modules re-run with the screen check gated in every cell; R notebook 22 re-run with a conflict part (145 checks). The C1.16 `added` fragment extended. |
| 2026-12-21 | `methods/lift-prior-conflict-draws` | C1.20 | [Derivation note](derivations/lift-prior-conflict-draws.md), decisions in §10 (the lead options throughout). Source read: Owen (2013), *Monte Carlo theory, methods and examples*, ch. 9 (§9.7 modes and Hessians, §9.11 defensive mixtures with Theorem 9.5 after Hesterberg 1995, §9.12 mixture denominators). Prototype: candidates A (today), B (control from its posterior, the C1.16 decision-6 alternative), C (joint normal approximation) and D (joint Laplace mixture), against exact probabilities by quadrature; B fails under strong conflict, C when the effect lies far outside the prior; D holds in all 434 cases. Pruning prior components by prior weight was found to drop posterior mass and was replaced by pruning combinations by posterior mass. |
| 2026-12-21 | `methods/ratio-metrics-delta-impl` | B1 | Implemented ([derivation note](derivations/ratio-metrics.md), §10 and the status line): with `unit_col`, per transaction, the delta-method test of the ratio of totals replaces the order-level routes; per visitor rows are summed per unit first; `ratio_test_from_sums` on six sums per arm (`RatioSums`); new flag `orders_not_clustered` without `unit_col`; `analysis_settings.unit_col` and the unit ids in the input hash. Calibration module `test_ratio_metrics` (41 cells, about 30 s, in the CI matrix): each tail 1.8–3.0% from 50 buyers an arm, interval misses 4.4–5.7%, global p-value with three or four arms 3.4–4.4%. R notebook 23 (base R): 254 checks; R validation total 9723. |
| 2026-12-21 | `methods/ratio-metrics-delta` | B1, stage plan | B1 moved into stage 3, ahead of C1.20 and C1.17: `AnalysisUnit.PER_TRANSACTION`, the default unit of the continuous engine, treats orders as independent, so its standard errors are too small with no flag; C1.17 adds an output, while B1 fixes a shipped default. Order in stage 3 now B1 → C1.20 → C1.17. [Derivation note](derivations/ratio-metrics.md), decisions in §10 (the lead options throughout). Source read: Deng, Knoblich & Lu (2018, arXiv), §2–§3. Prototype (36 null cells × 2,000 experiments, under 5 minutes on 8 processes; tails and relative-lift coverage at 10,000 a cell; three and four arms): the engine on order rows 4.1–5.4% without a user effect, 5.6–35% with one; the delta method 4.0–6.2%; Fieller covers the relative lift in 0.940–0.957 at 50 buyers. |
| 2026-12-20 | `methods/lift-prior-history-impl` | C1.20 (new) | New item C1.20: posterior draws that hold when the lift prior and the data conflict, after the C1.16 calibration found reports of 1.0 under near point-mass priors that the low-ESS flag does not always catch. Placed after C1.17 in stage 3. |
| 2026-12-20 | `methods/lift-prior-history-impl` | C1.16 | Implemented: [derivation note](derivations/lift-prior-history.md), status and what was settled. `estimate_lift_prior` and `MixtureLiftPrior`; the weights by a log-barrier interior-point method (Boyd & Vandenberghe, Algorithm 11.1) after R notebook 22 showed EM stopping up to 0.004 below the maximum log likelihood; draws moved to `foe/bayesian/draws.py` (the engine passed the module size limit), with the top-up to a standard error of 0.005 (worst call 330 → 87 ms after computing each batch's log weights once); `LiftPriorSettings.scales`/`weights`; facade and schemas (`MixtureLiftPrior.json`). New diagnostic flag `low_effective_sample_size` after the calibration found a report of 1.0 whose posterior under a near point-mass prior (K = 10) is about 0.6. Calibration modules `test_lift_prior_history` (30 tests, about 4 minutes on 4 workers) and `test_lift_prior_history_reference` (33 tests), engine runs chosen by a closed-form screen; in the CI matrix. R notebook 22 (91 checks, about 2 minutes). Risk-flags page (C1.16 section, flag row), fragment `lift-prior-history.added.md`. |
| 2026-12-20 | `methods/lift-prior-history` | C1.16 (note) | [Derivation note](derivations/lift-prior-history.md), decisions in §10 (centre 0 after a likelihood-ratio gate for an estimated centre fired under fat tails with a true centre of 0; inputs as counts only; at least 10 past experiments; the lead options otherwise). Sources read: Stephens (2017, PubMed Central; in part), Azevedo et al. (working version on the first author's site, and their 2019 overview), Goldberg & Johndrow (2017, arXiv), Gelman (2006, preprint), Veroniki et al. (2016, PubMed Central; in part); Deng (2015) not retrievable, cited through Azevedo et al. Prototype (about 3½ minutes on 8 processes): 7 worlds (C1.7's three normal ones, a shifted one, Student t with 1.3 and 2.3 degrees of freedom, 70% null), 10–300 past experiments, 7 estimators, 400,000 new experiments a cell, closed-form posteriors checked against Beta draws weighted by the prior (within 0.018). The zero-centred scale mixture is right in 0.94–0.98 of its reports of 0.95 or more from 30 past experiments in the normal and t worlds (default 0.75–0.91); normal priors 0.81–0.86 at 1.3 degrees of freedom; Student t and centred fits collapse below 100; shifted and null-heavy worlds 0.81–0.94; the engine's effective sample size under a narrow fitted prior falls to 555 of 100,000 draws (standard error up to 0.021). |
| 2026-12-19 | `methods/sample-tests-impl` | C8.1 | Implemented: [derivation note](derivations/sample-tests.md) §1–§7, with what was settled in its status. New package `foe.hypothesis` with `test_rate` (corrected score by default, `exact`, `mid-p`), `test_mean` (the lognormal route of C1.11, `method="t"`), `test_paired_rates` (Tango's score test and interval; exact conditional and mid-p at λ₀ = 0) and `test_paired_means` (t on the differences); result model `SampleTestResult` with `SampleEstimand` and `SampleTestMethod`, schema `SampleTestResult.json`. `foe.stats.distributions` gains `t` and `binom`; `foe/stats/sample_tests.py` holds the statistics and limits. Calibration slice `tests/calibration/test_sample_tests.py` (about 35 s on 4 processes): 30 cells pass; the corrected score's tail means from 5 expected events 0.0245–0.025, the exact tests at most nominal, McNemar's mean 0.0506 from 20 discordant pairs, Tango's interval 0.023–0.025 a side; the lognormal route 0.025–0.032 a tail on lognormal data; strict expected failures for the skewed cells (Gamma 0.5 at 30: 0.109, Lomax 3 at 100: 0.083, skewed paired differences: 0.118) and a non-strict one for the route at log sd 1.5 and 100 values (0.041). R notebook 21 (4,738 checks, base R, about 5 s). Worked cases: NIST §7.2.2, §1.3.5.2 (data file `zarr13.txt`), §7.2.4.1, and Fagerland et al. (2013), Table 6. `docs/sample-tests.md`; fragment `sample-tests.added.md`. |
| 2026-12-19 | `contract/short-history-forecasts-fix` | C1.14, C1.18 | Implemented: [design note](design/short-history-forecasts.md) §5–§7, with what was settled in its status. `ForecastingEngine.fit` and `run_seasonal_forecast`: no yearly terms under a year of history; from a year on, the setting with the smaller error on the last `periods` points; `yearly_seasonality` overrides; `yearly_seasonality` and `yearly_seasonality_reason` in the result; intervals from 300 posterior draws by default (`interval_method="map"` to opt out); `seed` (default 0) echoed, the caller's random state restored (C1.18). The monthly 24-period warning is replaced by the warning under a year. Every maximum a posteriori fit uses LBFGS: Newton's method, the model's choice under 100 rows, took about 8 s on two years of monthly data with yearly terms. Calibration slice `tests/calibration/test_forecast_history{,_364,_548,_548_yearly}.py` on four CI runners (40 replicates a cell; the 548-day cells split by yearly amplitude after taking 10.5 minutes on one runner, the others about 4 minutes): all 20 cells pass, error within 2 points of the better fixed setting, coverage 0.93–0.99 without a yearly pattern; the yearly-pattern cells up to 364 days are coverage reference rows (0.85–0.99; 0.89 at 240 days, 0.85 at 364). New `tests/test_pretest_forecasting.py`; table in `docs/reference/forecasting.md`; fragment `short-history-forecasts.changed.md`. |
| 2026-12-19 | `methods/sample-tests` | C8.1 (note) | New section C8 and item C8.1; [derivation note](derivations/sample-tests.md), decisions in §10. Goal (§1) rephrased: best-in-class inference engine for A/B/n testing, causal inference and hypothesis testing; the README's opening, the package description (`pyproject.toml`) and the site description (`mkdocs.yml`) follow it. Sources read: Fagerland et al. (2013, open on PubMed Central; Table 6 examples reproduced), Tango's interval via Romano et al. (2013) and a trial's analysis plan (tier 2), NIST e-Handbook (t-tests, exact interval); Laud (2017) and Krishnamoorthy & Mathew (2003) as read for C1.9 and C1.11. Prototype: single rates and paired rates by exact enumeration (2 s), one and paired means by Monte Carlo (50 s). The corrected score holds a single rate's tails from 5 expected events, the exact test at or below 0.025 everywhere; Tango's interval holds paired rates from 5 discordant pairs; the t-test on skewed data rejects "below μ₀" up to 0.28 a tail, the lognormal test holds 0.019–0.042 on lognormal data; non-lognormal skewed data and skewed paired differences have no method that holds. |
| 2026-12-19 | `contract/short-history-forecasts` | C1.14 (note) | [Design note](design/short-history-forecasts.md), decisions in §9. Sources read: Taylor & Letham's open preprint (Fourier seasonality, N = 10 yearly; maximum a posteriori fit, full posterior inference for parameter uncertainty; "we do not expect the uncertainty intervals to have exact coverage") and Hyndman & Athanasopoulos (annual seasonality may be ignored with 180 days; intervals too narrow without parameter uncertainty); neither gives a minimum history. Prototype (daily series, 14–730 days, yearly pattern 0 or ±20%, 200 or 5,000 a day, both modes, 40 replicates, about 3 minutes on 12 processes): yearly terms below a year cost 6.5–13% at 120–240 days and multiples of the level at 14–60 days; off below a year and a holdout choice from a year on is within 0.1 point of the better fixed setting in 18 of 24 cells; 95% coverage 0.40 at 14 days and 0.80 at 30 with the maximum a posteriori fit, 0.95–1.00 with posterior sampling (1–7 s a target). |
| 2026-12-19 | `contract/plan-method-switch-fix` | C1.19 | Implemented: [design note](design/plan-method-switch.md) §2–§7, decisions in §8. `foe/analysis/plan.py`: `stopped_before_plan` when the visitors are fewer than planned and the planned or the used method is fixed, exact or Bayesian. `foe/analysis/recommend.py`: the hold when the plan's or the used method is fixed or exact, whatever method produced the result, `stop_and_rollback` included (`harm_shown` false, the used method's evidence kept, its reading in the rationale "for the record"); a Bayesian plan run as fixed or exact names the plan's method. `RULE_VERSION` "3" (schema snapshots of `Recommendation` and `AnalysisResult`: the default and the `caveats` description). `docs/risk-flags.md` row. Tests in `tests/test_analysis_plan.py` (every row of §3, harm, the planned sample, JSON round trip). No calibration module uses a plan. Default suite 2001 passed. Fragment `plan-method-switch.changed.md`. |
| 2026-12-19 | `test/recommendation-calibration-split` | A2, C1.3 | The recommendation's calibration cells split over two modules, each on its own CI runner: `test_recommendation.py` (fixed, Bayesian) and `test_recommendation_sequential.py` (mixture sequential, group-sequential), shared code in `tests/calibration/_recommendation.py`. Cell ids, seeds and the report are unchanged (132 rows identical). On 4 workers: one module of 3¾ minutes becomes 2 and 2½ minutes (CI had taken about 7). Test-only. |
| 2026-12-19 | `contract/plan-method-switch` | C1.19 (note) | New item and [design note](design/plan-method-switch.md), decisions in §8. A fixed or exact plan stopped at half its sample and run as Bayesian, mSPRT or group-sequential ships (C1.2 decisions 6 and 9 together); the sequential switches do not raise `stopped_before_plan`. Null simulation through `analyze`: 2.6% of experiments ship when the plan is followed, 6.1% with a Bayesian look at half. Fix: the hold and the flag by the planned method too; Bayesian plans keep decision 9; `rule_version` "3". |
| 2026-12-19 | `pretest/tail-sample-size` | C1.12 | Implemented: [derivation note](derivations/tail-sample-size.md) §6–§7, with what was settled in its status. `PretestEngine.calculate_tail_sample_size` (skewness supplied or from a history, `allocation`, `tail_tolerance` default 0.2, `power_plan` for the binding size, growth ratio), `sample_skewness`, `skewness_growth_ratio`; `calculate_fixed_sample_size_continuous` takes `allocation` (default unchanged) and returns `n_control`, `n_per_challenger`. Calibration `tests/calibration/test_tail_sample_size.py` (16 cells, about 2 minutes, added to the CI matrix): every tail within 1.4·ε; worst 1.27·ε at ε = 0.01 (1:9; the note's 1:4 runs held 0.01) and 1.32·ε at 0.005. Unit tests `tests/test_pretest_tail.py`; R notebook 20 (134 checks, about 30 s); `docs/risk-flags.md` heavy-tail section. Fragment `tail-sample-size.added.md`. |
| 2026-12-19 | `methods/tail-sample-size` | C1.12 (note) | [Derivation note](derivations/tail-sample-size.md), decisions in §10. Gong et al.'s Theorem 3 read in the paper; with the history's distribution in both arms N_min⁽¹⁾ = (c(z)γ/ε)²(k − 1)²/k, zero with equal arms, the one-sample size as k grows (Kohavi et al.'s 355·γ² is the same formula at ε = 0.0045). Prototype: N_min⁽¹⁾ holds ε = 0.01 at a 1:4 split (worst +0.0094), exceeds ε = 0.005 by up to 40%; N_min⁽²⁾ misses in every cell; the plug-in skewness from a history understates the size for heavy tails (lognormal 1.5: 0.16 of the true size at 10,000 rows, 0.57 at 1,000,000). |
| 2026-12-19 | `test/worked-cases` | C1.6 | Implemented: [design note](design/worked-cases.md) §4–§8, with what was settled in its status. `tests/worked_cases/`: `test_case_nist_handbook.py` (ANOVA, Tukey, Kruskal–Wallis, Levene, pooled t; data files `gear.txt`, `auto83b.txt` with NIST's citation and credit line), `test_case_delacre_2019.py`, `test_case_kim_2016.py`, `test_case_fabijan_2019.py`, and the Reboussin, Laud, Agresti & Min, Zou & Donner and Krishnamoorthy & Mathew checks moved from the unit modules; `docs/worked-cases.md` with `tests/test_worked_cases_page.py`. `ols_hc3` scales its columns before the SVD (regression tests against exact rational least squares); Lin calibration 496 passed, expected failures unchanged; R notebooks 01, 14, 17 pass in full. Fragment `least-squares-scaling.fixed.md`. Default suite 1896 passed. Next: C1.12. |
| 2026-12-19 | `contract/worked-cases` | C1.6 (note) | [Design note](design/worked-cases.md), decisions in §9. Prototype: the e-Handbook's one-way ANOVA (F 9.5911, p 0.00325), Tukey intervals, Kruskal–Wallis (13.690 with the tie correction against 13.678 without), Levene (1.705918; the printed 1.705910 is off, exact 1.7059177) and pooled t (12.620591) match; Welch's ANOVA on Delacre et al.'s example (W 4.6071, df 59.3185; printed 4.61, 59.32), Kim's two-proportion sample size (291) and Fabijan et al.'s SRM example (p 1.82·10⁻⁶, below the printed 1 in 500,000) match. NIST's Statistical Reference Datasets are left out of this phase (no right to redistribute); they showed FOE's ANOVA at the float64 floor and `ols_hc3` losing digits and dropping a column on badly scaled designs, fixed by scaling the columns before the SVD. Fay & Hunsberger, Gronau et al., Hawila & Berg, Lin, Johari et al., Lewis, Lee & Lee and Cook give no usable case; Lydersen et al. has no authorized open copy; OpenStax is excluded by its terms. |
| 2026-12-18 | `release/3.6.0` | Release | Version 3.6.0: the analysis plan (C1.2) and the property tests' fixes (C1.4): the SQL builders' regular-expression filter, score intervals with very unequal arms, precision at large offsets and overflow, degenerate inputs, and Monte Carlo draws per arm (seeded Bayesian and lognormal results move once within Monte Carlo error). A minor release: no public name removed, `schema_version` unchanged. Changelog built from six fragments with a summary; version 3.6.0 in pyproject and `foe/core/version.py`; README pins v3.6.0. The downstream consumer's tests (main at the 3.4.0 pin) pass against this tree, 123 of 124; the one failure is its own pin test, which already fails on its main. Next: C1.6. |
| 2026-12-18 | `contract/property-tests` | C1.4, C1.18 | Implemented: [design note](design/property-tests.md) §3–§8, with what was settled in its status. `tests/properties/`: 13 modules, one per engine family (conversions, sequential, SRM, continuous, Lin, Bayesian projections, interaction, behavioral, pre-test, power and risk, forecasting, viz, SQL), 206 tests and one strict expected failure, about 32 s in the default suite; `hypothesis` in the dev extra, profiles `ci` (derandomized) and `explore` in `tests/conftest.py`. Fixes: group means centred by the pooled mean in the ANOVA and post-hoc tests (1.9e-5 at an offset of 10¹², was 1.5e-3), Lin's continuous outcome fit around its mean (p moved 0.0002 → 0.0005 at 10¹², now 4e-5), values that overflow raise a `ValueError`, a random stream per arm in the Bayesian engine and the lognormal route (equivalent calls give identical results; seeded results move once), `prob_being_best` clipped to [0, 1]; the score interval for the difference with very unequal arms (cubic solved for the smaller arm, search outward from the observed difference, complement side for rates above one half: limits match a 60-digit reference to 1e-10, mirror to 6e-12; R notebook 13 still 732/732); NaN or crashes on degenerate inputs in `run_welch_inference`, the sample-size and power planners, forecasting cross-validation (a day with value 0) and three charts; the SQL builders' `REGEX` filter could be closed early by a backslash before a quote and now travels in a regular literal (`regex_literal`), line breaks escaped. Regression tests in the oneway, Lin, score and Bayesian test modules. Calibration modules rerun: fixed horizon, Lin, continuous (1,640 passed), Bayesian rules and reliability, recommendation, methods disagree, Boschloo (1,429 passed). New item C1.18: forecast intervals come from unseeded random state (up to 14% apart between identical calls). Fragments `large-offsets.fixed.md`, `order-free-draws.changed.md`, `score-interval-unequal-arms.fixed.md`, `degenerate-inputs.fixed.md`, `sql-regex-filter.fixed.md`. |
| 2026-12-18 | `contract/properties` | C1.4 (note) | Design note for property-based tests: invariance (renamed and reordered arms, shuffled rows and looks, rescaled continuous metrics, affine covariates), symmetry (swapped arms, complemented conversions), monotonicity, and degenerate and extreme inputs, for every engine. Prototype (engines of `analyze()`, SRM, continuous, Lin): everything holds except precision at large offsets (FOE's ANOVA 1.5e-3 relative error at an offset of 10¹² against a floor of 1.9e-5, reached by subtracting the grand mean first; Lin with the outcome shifted by 10¹²: p 0.0002 → 0.0005), overflow near 10²⁰⁰ failing inside the result model, and Monte Carlo results (Bayesian, lognormal route) that depend on arm order within their Monte Carlo error. Decided: `hypothesis` in the dev extra (derandomized in CI); centring fixes; overflow as `ValueError`; Monte Carlo draws made independent of arm order (a stream per arm seeded from the seed and the arm's data, Bayesian engine and lognormal route; seeded results move once within Monte Carlo error); property tests in the default suite within about 30 s. |
| 2026-12-18 | `contract/plan` | C1.2 | Implemented: [design note](design/analysis-plan.md) §3–§9. `AnalysisPlan` (`foe/core/models/plan.py`: primary metric, variants and split, method, alpha, options, sensitivity methods as `PlannedCheck`s, planned visitors for the fixed-horizon methods; MDE, power, id and notes recorded; validated when built, τ = mde² for the sequential test) with `plan_hash()` (SHA-256 of canonical JSON: defaults filled in, None, empty lists and the Bayesian seed left out; reference hash pinned in the tests). `analyze(plan=..., plan_hash=..., metric=...)` takes its choices from the plan (`method` now defaults to None, `fixed` without a plan), raises on a hash that is not the plan's, and reports `AnalysisResult.plan_check` (deviations with field, planned, used, flag; `follows_plan`) and `analysis_settings.plan_hash`. Six diagnostic flags: `metric_added_post_hoc`, `method_changed`, `alpha_changed`, `options_changed`, `arms_changed`, `stopped_before_plan`; visitors above the plan and changed sensitivity methods recorded without a flag. Recommendation `rule_version` "2": `stopped_before_plan` on a fixed or exact primary gives `continue_collecting_data`. Options models moved to `foe/core/models/options.py`; `FIXED_HORIZON`, `DEFAULT_ALPHA` to `methods.py`. Tests `tests/test_analysis_plan.py` (59); schemas, public API, risk-flags page, README, stability page. Fragment `analysis-plan.added.md`, for 3.6.0. |
| 2026-12-18 | `contract/analysis-plan` | C1.2 (note) | Design note for the analysis plan: an `AnalysisPlan` the caller writes before the data (primary metric, variants and split, method, alpha, options, sensitivity methods, planned visitors; MDE and power recorded), hashed (SHA-256 of canonical JSON, defaults filled in, None left out); `analyze(plan=...)` takes its choices from the plan, an explicit argument that differs is a deviation, reported in `AnalysisResult.plan_check` and as diagnostic flags (`metric_added_post_hoc`, `method_changed`, `alpha_changed`, `options_changed`, `arms_changed`, `stopped_before_plan`); `stopped_before_plan` on a fixed or exact primary gives `continue_collecting_data` (A2 `rule_version` "2"). Covariates, roles, correction, estimand and looks wait for the items that make them checkable. Simulated motivation: post-hoc one-sided 10%, stopping at half 8.3%, four looks 12.6%, extending to 150% 7.7%, keeping the best of three arms 12.5%, at a nominal 5%. |
| 2026-12-18 | `release/3.5.0` | Release | Version 3.5.0: the machine-readable recommendation (A2) and sensitivity checks next to one primary analysis with the `methods_disagree` flag (C1.1). A minor release: field names and `schema_version` unchanged, new field `AnalysisResult.sensitivity` (empty by default), new optional field `sensitivity_methods`, no numbers change. Changelog built from two fragments with a summary; version 3.5.0 in pyproject and `foe/core/version.py`; README pins v3.5.0. Next: C1.2. |
| 2026-12-18 | `contract/sensitivity` | C1.1 | Implemented: [design note](design/primary-analysis.md) §3–§8. `analyze(sensitivity=[...])` runs `fixed`, `exact` or `bayesian` next to a fixed-horizon primary (names or options models), reported as `SensitivityCheck`s in `AnalysisResult.sensitivity` with one `Verdict` per challenger (benefit / harm / none / untestable, next to the primary's, at the primary's one-tail level τ, with evidence paths); the primary's comparisons, flags and recommendation unchanged (tested). New diagnostic flag `methods_disagree` (risk-flags page), new optional field `analysis_settings.sensitivity_methods`; `AnalysisMethod` moved to `foe/core/models/methods.py`. Unit tests `tests/test_sensitivity.py` (37). Reference rows `tests/calibration/test_methods_disagree.py` (40 rows, about 1½ minutes): disagreement at most 1.8% with equal arms, up to 5.3% with 4:1 arms at a 1% base rate; the exact method has no rows (2 s an analysis). Fragment `sensitivity-checks.added.md`, for 3.5.0 with A2. Next: C1.2. |
| 2026-12-18 | `contract/primary-analysis` | C1.1 (note) | Design note for one primary analysis: `analyze(sensitivity=[...])` runs other fixed-horizon methods next to the primary, reported in `AnalysisResult.sensitivity`; the primary's comparisons and recommendation never change; `methods_disagree` (diagnostic) when a check's verdict (benefit / harm / none) differs for some challenger. Prototype (fixed against Bayesian, 4,000 experiments a design): at each method's own level the verdicts differ in 3.1–11.4% of experiments, mostly from the level mismatch (two-sided 5% against one-sided 95%); at matched one-tail levels in 0.1–1.5%. So verdicts are compared at the primary's tail level. No checks for sequential primaries; the exact method takes 45 s at 1,000 visitors an arm. Decisions in §9: sensitivity methods opt-in (the SRM check still runs on every call), the exact method keeps its cap, a check's own flags stay on its comparisons, `analysis_settings` echoes the methods (plan checks are C1.2). |
| 2026-12-18 | `contract/recommend` | A2 | Implemented: [design note](design/recommendation.md) §3–§9. `foe.analysis.recommend(result)` and `analyze(recommend=True)` fill `AnalysisResult.recommendation` (`Recommendation`, `VariantRecommendation`, `Evidence`, enums `RecommendedAction` and `EvidenceKind`, in `foe.analysis` and `foe.core.models`, with schemas). Rules per method as decided; evidence values checked against the fields they name. Calibration module `tests/calibration/test_recommendation.py` (128 cells, about 2¾ minutes on 8 workers, 3¾ on 4; every gated cell passes: ship without a difference at most 3.1% fixed, 6.3% Bayesian (the C1.15 cell, exact rate 5.25%), 0.6% mSPRT, 2.5% GSD); the exact method has no cells (same rule code as fixed; C1.3 gates its test). Unit tests `tests/test_recommend.py` (39). `docs/stability.md`: action codes and evidence kinds are public like flag codes. Fragment `recommendation.added.md`, for 3.5.0. Stage 2 done; next C1.1. |
| 2026-12-18 | `contract/recommendation` | A2 (note) | Design note for the recommendation: a closed `RecommendedAction` enum with `variants` in place of `ship_<variant>`, `stop_and_rollback` only from the sequential methods (harm elsewhere is `do_not_ship` with `harm_shown`; rolling back is the caller's decision), every winner listed when several win, one action per challenger plus a top-level action by precedence, evidence that points at the source fields, `recommend(result)` and `analyze(recommend=True)`. Rules per method; the mSPRT is read at its first crossing (its status is not sticky) and the GSD direction from `z_score`. Prototype: with three challengers and no difference, today's Bayesian 0.95 band ships in 13.0% of experiments, a Šidák-type level 0.95^(1/k) in 4.9%. Always-valid and repeated p-values left to a later item. Calibration module planned. Bayesian `ship` at P(beat control) ≥ 0.95^(1/k); diagnostic flags carried as caveats; always-valid and repeated p-values moved to new item C1.17 (own derivation note and oracle). |
| 2026-12-16 | `release/3.4.0` | Release | Version 3.4.0: the `analyze()` facade (A4b) and the calibrated conclusion texts (C1.7), with the monetary loss-bound fix. A minor release: field names and `schema_version` unchanged, new optional field `srm_alpha`, no numbers change. Changelog built from three fragments with a summary; version 3.4.0 in pyproject and `foe/core/version.py`; README pins v3.4.0. Next: A2. |
| 2026-12-16 | `contract/analyze` | A4b | Implemented: [design note](design/analyze-facade.md) §4–5, decisions 8–13 added for the engines as they are after C1.7. `foe.analysis.analyze` (also `from foe import analyze`; new `foe/__init__.py` loads it lazily) runs the SRM check at 0.01 and then `fixed`, `exact`, `bayesian`, `sequential` or `group_sequential`, and returns `AnalysisResult` (`arms`, `srm`, `comparisons` in arm order, the deduplicated union of `risk_flags`, the method's `analysis_settings` with the new optional `srm_alpha` and `expected_ratio`, `to_arrays()`; `guardrails` / `secondary` empty, `recommendation` None). Options models `FixedOptions`, `ExactOptions` (new), `BayesianOptions` (the C1.15 priors and `history`), `SequentialOptions` (`tau` required), `GroupSequentialOptions` (`max_visitors` required) in `foe.core.models`, with schemas. `alpha` maps to `confidence_level`; the Bayesian method refuses one. `looks` (`SequentialDataPoint`) checked against the counts. Tests `tests/test_analyze_facade.py` (each method equals a direct engine call); public API and schema snapshot updated; reference page `foe.analysis`. Fragment `analyze-facade.added.md`, for 3.4.0 with the C1.7 fragments. Next: A2. |
| 2026-12-16 | `calibration/statements` | C1.7 | Implemented: [design note](design/calibrated-statements.md). (a) `tests/calibration/test_bayesian_reliability.py`: seven designs drawn from the engine's own prior (flat, history with narrow and medium priors, 1 : 4 splits both ways, three arms with a prior at +5%), 4,000 experiments each, every bin within 4 standard errors (108 gated bins, largest 2.5), `prob_being_best` with three arms; eight small-effect worlds as reference rows (reports of 95% or more right in 66–98%); about 40 s with 8 workers; in the CI matrix. (b) every conclusion generator rewritten to the note's §5 rules, with shared formats in `foe/core/wording.py` and new optional arguments (`ci_diff` and `alpha` for the z-test and Boschloo texts, `num_challengers`, `p_label`); Bayesian labels "Likely better" / "Likely worse", "Asymmetric Bet" removed, multiplicity named; interaction texts on the log-odds scale; three monetary texts that contradicted their fields fixed (`LESS` "at most", a doubled minus sign, a range said to include zero). `tests/test_conclusion_statements.py` (vocabulary, consistency, end to end; 42 tests); 51 text assertions updated; claim ids of `test_bayesian_rules` renamed. R notebook 19 (38 checks, about 3 minutes), notebook 15's text. Calibration note §10.8, risk-flags page (small-effect table), derivation note. New item C1.16. Fragments `conclusion-texts.changed.md`, `monetary-conclusion-texts.fixed.md`. |
| 2026-12-16 | `release/3.3.0` | Release | Version 3.3.0: the Bayesian priors (C1.15: default lift prior N(0, 1), `history=` split between the arms, Monte Carlo standard errors), Boschloo's exact unconditional intervals (C1.10), Lin's adjustment with a skewness-corrected score on binary outcomes and the covariate-mean variance (C1.13), the reduction-factor guidance and the known rates of the Bayesian decision rules; `get_informed_beta_prior` and `mc_margin(p, ess)` deprecated. A minor release: field names and `schema_version` unchanged, new optional fields. Changelog built from six fragments with a summary; version 3.3.0 in pyproject and `foe/core/version.py`; README pins v3.3.0. Next: C1.7, then A4b (3.4.0). |
| 2026-12-16 | `methods/bayesian-priors` | C1.15, C1.3 | Implemented: [derivation note](derivations/bayesian-priors.md). `BayesianEngine` gives every challenger's log lift a normal prior, `DEFAULT_LIFT_PRIOR` N(0, 1) when none is passed (Gronau, Raj K. N. & Wagenmakers 2021, §3.3, tier 1), so independent Beta priors on the arms no longer favour the smaller arm: "Strong Winner" at most 5.25% on the flat-prior grid (was up to 8.4%; no per-arm Beta prior holds it, Jeffreys's included). `history=History(conversions, visitors, weight)` splits the pseudo-observations between the arms in proportion to their visitors (FOE's construction), at most 5.0% after any drift on the grid (was up to 80%). `prob_beat_control_mc_se` and `prob_being_best_mc_se` (Owen 2013, eq. (9.9), tier 1) replace the Kish margin: coverage 94–96% (was down to 77%); `mc_margin(se=...)`; `get_informed_beta_prior` and `mc_margin(p, ess)` deprecated. Priors moved to `foe.bayesian.priors`. Calibration (420 tests, about 2¼ minutes, two-pass crossing search): no expected failure; history grid widened; shared informed prior as reference rows; family-wise rows with three challengers dropped (about 11% by engine simulation); margin seeds in disjoint blocks per cell. R notebook 18 (33 checks), notebook 15 rebuilt (146), notebook 03 (48); calibration note §10.7; risk-flags page; fragments `bayesian-priors.fixed.md`, `informed-prior-and-kish-margin.deprecated.md`. Howard (1998) not read (cited through Gronau et al.). |
| 2026-12-16 | `methods/lin-unequal-arms` | C1.13, C1.3 | Implemented: [derivation note](derivations/lin-unequal-arms.md). `run_lin_adjustment` tests binary outcomes with a skewness-corrected score (Laud 2017, eq. (3)) from the binomial variance and third moment at the regression fitted under the null by least squares (`foe.stats.regression_score`); `ci` and `ci_relative` invert it (`ci_relative_method` `"scas"`); with a constant covariate it is C1.9's test. Every outcome's `std_err`, test and intervals add the covariate mean's variance (Ye, Shao, Yi & Zhao 2023, §3.4), so `ci` covers the population effect when slopes differ. Calibration (603 cells, about 70 s): binary false positives at most 5.3% (was up to 23.1%), binary tails at most 3.1% (was 23.6%; 4 cells near the band), slope cells 2.3–2.7% (was 3.2–4.1%); `C1_13` removed, `HEAVY_TAILS` 31 lognormal cells, `NEAR_TOLERANCE` 80. Unit tests `tests/test_lin_score.py`; R notebook 17 (291 checks, base R), notebooks 01, 08, 14 re-run with the term; calibration note §9.7; risk-flags page; fragment `lin-adjustment-unequal-arms.fixed.md`. |
| 2026-12-16 | `fix/boschloo-intervals` | C1.10 (Boschloo), C1.3 | Implemented: [derivation note](derivations/boschloo-intervals.md). `BoschlooEngine` reports exact unconditional score intervals for `ci_diff` and `ci_relative` (tail method; Miettinen–Nurminen score without skewness correction; supremum over the closed nuisance range on a 100-point grid with a bounded search around the peaks; each limit the hull of the accepted set, by bisection and a one-unit window scanned at 0.005 unit); `ci_method` and `ci_relative_method` `"exact_unconditional_score"`; `ci_relative` defined with zero counts, so `relative_interval_undefined` no longer comes from this engine. New private module `foe/stats/exact_unconditional.py`, `compute_exact_intervals` in `foe.frequentist.confidence`. Measured: islands reach at most 0.76 unit; slivers narrower than a 0.02 step pushed a tail to 2.60%, at 0.005 to at most 2.52% (decision 4; an exact island search is left as future work); about 4 s a challenger at 100 : 400, 20 s at 1,000 : 1,000 (decision 6). Calibration: `SMALL_COUNTS_INTERVALS` (96) and the undefined-`ci_relative` row removed, interval cells from each table's exact p-value at the truth plus 36 cells on the engine's own intervals at 20 : 5; 823 tests, about 1½ minutes; [design note](design/calibration-gate.md) §7.5. Unit tests `tests/test_exact_unconditional.py`; R notebook 16 (base R, 288 checks), notebooks 08 and 11 re-pointed. Fragment `boschloo-exact-intervals.fixed.md`. |
| 2026-12-15 | `calibration/bayesian` | C1.3, C1.15 | Calibration cells of the Bayesian decision rules, `tests/calibration/test_bayesian_rules.py` (332 tests, 387 report rows, about 1¾ minutes; exact by quadrature): "Strong Winner" at most 5% with the flat prior and lift priors centred at 0, informed priors after drift, `mc_margin` coverage; reference rows for three challengers, lift priors away from 0, "Clear Loser" and the monetary rules. 15 strict expected failures under new item C1.15 (the shared Beta prior favours the smaller arm; the Kish margin). Known rates in the docstrings and on the risk-flags page; fragment `bayesian-decision-rule-rates.fixed.md`; R notebook 15 (138 checks, about 30 s); the calibration job lists the module. C1.3 done for every existing engine. [Design note](design/calibration-gate.md) §10, decisions 23–28. |
| 2026-12-15 | `roadmap/forecast-short-history` | C1.14 | New item: forecasts from less than two years of daily history. Yearly seasonality is always fitted (and on the pre-test route from 14 days), and in a pilot this raises the 30-day error from 1–2% to 7–16% at 120–240 days and to several times the level at 60 days. The 95% intervals covered 55–81% of held-out days. Placed at the end of stage 3; it does not block A4b. |
| 2026-12-15 | `main` | C1.3, workflow | The calibration suite leaves the default test run: `addopts` holds `-m "not calibration"` (coverage moved to the CI test job's own `--cov=foe`), and CI runs it in a new `calibration` job, one runner per module on Python 3.14, each keeping its JSON report as an artifact; `tests/test_ci_calibration.py` checks that the job lists every module. A plain `pytest` takes about 35 s (was about 9½ minutes); coverage without the cells 97.8%. The daily forecasting tests use two years of history: the engine's default model (multiplicative, yearly seasonality on) needs about 8 s per cross-validation refit on under a year of daily data, so the forecasting module took about 110 s (now about 8 s). [Design note](design/calibration-gate.md) §3.1, §3.5, §3.6, decision 1. |
| 2026-12-15 | `calibration/lin` | C1.3 (Lin's adjustment, reduction factor), C1.13 | Implemented: cells in `tests/calibration/test_lin_adjustment.py` (603 report rows, about 70 s with the designs in parallel processes): `run_lin_adjustment` reproduced per arm on arrays (fitted mean at the covariate mean, HC3 variance; binary outcomes from multinomial counts of (sessions, converted), normal and lognormal outcomes from rows) and checked against the engine; false-positive rates for 1 and 3 challengers and every alternative, `ci` and `ci_relative` tails at lifts 10% and 30%, heterogeneous slopes; φ's mean on binomial histories (`evaluate` takes a standard error for a mean), `run_synthesis` with the applied φ under shared daily shocks, and the CUPED ratio as φ as exact reference rows. Equal arms keep alpha; unequal arms fail on conversions (up to 19.6%, 23.1% with three challengers) and heavy tails (8.4%): 73 strict expected failures under new item C1.13 (with the heterogeneous-slope cells, whose population effect the sandwich undercovers), 35 in `HEAVY_TAILS`, 93 near the tolerance. Lin (2013) checked at tier 1. Text: `ExperimentInput.reduction_factor`, `run_synthesis` and `apply_cuped` no longer offer a CUPED variance ratio as φ (16% false positives at ρ = 0.7); schema regenerated; known error rates in `run_lin_adjustment`'s docstring and `docs/risk-flags.md`. R notebook 14 (base R, 264 checks, about 30 s). [Design note](design/calibration-gate.md) §9, decisions 18–22. Fragment `reduction-factor-cuped-guidance.fixed.md`. |
| 2026-12-15 | `release/3.2.0` | Release | Version 3.2.0: the continuous tests of means (C1.11): a dispersion per variant on the Gamma route, Welch's test on counts, the lognormal test of means with `mean_comparisons` and the `run_business_case` option. A minor release: field names and `schema_version` unchanged, test and statistic names change (listed in the summary paragraph). Changelog built from two fragments with a summary paragraph; version 3.2.0 in pyproject and `foe/core/version.py`; README pins v3.2.0. Next: the Lin and Bayesian C1.3 slices, Boschloo's intervals (C1.10), C1.7, then A4b (3.3.0). |
| 2026-12-15 | `methods/continuous-means` | C1.11, C1.3 | Follow-up ([derivation note](derivations/continuous-means.md) §9, items 9 and 11): the lognormality check runs each arm at the Šidák level 1 − 0.95^(1/G), so it rejects 5% of lognormal data sets whatever the number of arms (heuristic route on lognormal data at most 7.1%, was 11.4%; Lomax cells no worse); the calibration module computes the lognormal test in two stages (exact where the decision is close) and its designs in parallel processes (`FOE_CALIBRATION_WORKERS`): 14 minutes → about 2. `HEAVY_TAILS` 237 strict, `NEAR_TOLERANCE` 185. R notebooks 12 and 04 use the new level. |
| 2026-12-15 | `methods/continuous-means` | C1.11, C1.3 | Implemented: [derivation note](derivations/continuous-means.md) §4.6, §9. Gamma route and two-part spend test: a Pearson dispersion per arm with Welch's test on the log-means (`foe/continuous/gamma_means.py`); count route: Welch's ANOVA on the counts, the NB2 fit only for `dispersion_alpha`; Welch's test with one constant group by its limit (`foe/stats/oneway.py`); heuristic route: the lognormal test of means (`foe/continuous/lognormal.py`, Krishnamoorthy–Mathew generalized variable, 100,000 draws, fixed seed, D'Agostino check on the logs with at least 8 values per arm, overall test with the large-sample metric) with post-hocs vs the control; new optional field `mean_comparisons` (`MeanComparison`) and a `run_business_case` option; schemas regenerated. Calibration: Lomax, lognormal-interval and large per-visitor cells, `C1_11` replaced by `HEAVY_TAILS` (250 strict) and `NEAR_TOLERANCE` (194), module 700 tests, about 14 minutes. Unit tests `tests/test_lognormal_means.py`, `tests/test_continuous.py`; R notebook 12 (209 checks, about 100 s), notebook 04 sections 2–3 re-run (section 1 needs packages not installed here). Fragments `continuous-tests-of-means.fixed.md`, `lognormal-test-of-means.added.md` (release 3.2.0). |
| 2026-12-15 | `methods/continuous-means` | C1.11, C1.12 | Derivation note [continuous-means](derivations/continuous-means.md): per-arm dispersion (Gamma both units, NB2 via Welch on counts) removes the error that does not shrink; no in-sample heavy-tail fix exists (Bahadur–Savage) and none of five candidates holds at the grid's sizes; a lognormal test routed by a check on the log values holds alpha on lognormal cells. Decisions recorded; new item C1.12 (sizing from history). |
| 2026-12-15 | `release/3.1.0` | Release | Version 3.1.0: the fixed-horizon score test and intervals (C1.10), the group-sequential score statistic (C1.9) and the mSPRT futility wording; a minor release because the conclusion text changes. Changelog built from three fragments with a summary paragraph; README pins v3.1.0 (pyproject and `foe/core/version.py` were bumped on main). Next: the C1.11 note, both parts together. |
| 2026-12-15 | `methods/fixed-horizon-score` | C1.10 (fixed horizon), C1.11, C1.3 | Implemented: [derivation note](derivations/fixed-horizon-score.md). `run_synthesis` tests with the skewness-corrected score (C1.9's statistic) and reports Laud's (2017) score intervals for the difference and the ratio (`foe.stats.score.score_interval_difference`, `score_interval_ratio`; `ci_relative_method` `"scas"`); the 0%/100% fallback branch removed; `standard_error` unchanged. Calibration: 152 strict expected failures → 4 (sparse). Unit tests `tests/test_score_intervals.py`; R notebook 13 (base R, 732 checks); notebooks 01, 08, 11 re-pointed, 05 reworded. C1.10 moved ahead of the Lin and Bayesian slices; C1.11's two parts to be fixed together. Fragment `fixed-horizon-score-test.fixed.md`, for release 3.1.0 with the C1.9 fix and the mSPRT wording (A4b moves to 3.2.0). |
| 2026-12-15 | `calibration/continuous` | C1.3 (continuous metrics), C1.11 | Implemented: continuous-metric cells in `tests/calibration/test_continuous_metrics.py`, Monte Carlo (20,000 replicates): the engine's routes reproduced on arrays (heuristic with normality and Levene routing, Gamma Wald test, two-part hurdle, NB2 likelihood-ratio test on count histograms) and checked against `run_comparison_suite`; lognormal shapes 0.5/1/1.5 equal and unequal, per transaction (50, 200 control rows) and per visitor (2,000, 10,000 control visitors, 5% buy), splits 1:4/1:1/4:1, 1 and 3 challengers; Games-Howell and Tukey–Kramer intervals, the monetary interval, winsorized data with caps from the pooled buyers. 220 of 420 cells fail (shared dispersion, heavy tails): 177 strict expected failures pointing to new item C1.11, 82 near the tolerance not strict. About 2 minutes. R notebook 12 (base R, 142 checks, about a minute). [Design note](design/calibration-gate.md) §8, decisions 14–17. Test-only. |
| 2026-12-14 | `calibration/boschloo` | C1.3 (Boschloo), C1.10 | Implemented: Boschloo cells in `tests/calibration/test_boschloo_exact.py`, exact: the rejection region by bisection on the Fisher order with the engine's p-value, checked against the engine; false-positive rate at the grid's base rates and its largest over base rates (all pass, at most 4.99%); Newcombe and MOVER tails at lifts 0/10/30% (96 strict expected failures, C1.10 widened to these intervals); reference rows for test–interval disagreement and undefined `ci_relative`. Control visitors 20/50/100 (67 s). R notebook 11 (base R) recomputes exact rates of the fixed-horizon and Boschloo cells. [Design note](design/calibration-gate.md) §7, decisions 11–13. Test-only. |
| 2026-12-14 | `calibration/frequentist` | C1.3 (fixed-horizon), C1.10 | Implemented: fixed-horizon cells in `tests/calibration/test_fixed_horizon.py`, computed exactly by enumerating both arms' counts and held to the band of a 20,000-replicate cell (`evaluate_exact`; report rows gain `method` and `slack`); the engine's arithmetic is reproduced on arrays and checked against `run_synthesis` per design. Grid: base rate, control visitors, split 1:4 / 1:1 / 4:1, alternative, 1 and 3 challengers; `ci_diff` and `ci_relative` tails at lifts 10% and 30%; `ci_relative` undefined as reference rows. The C1.5 checks moved in with their claims; `tests/test_calibration_relative_lift.py` removed. With unequal arms the unpooled z exceeds alpha (up to 7.4% at 12.5 expected conversions in the smaller arm, 6.1% at 50): 149 strict expected failures pointing to new item C1.10, done after the other C1.3 slices; 3 more in the sparse equal-arm design. [Design note](design/calibration-gate.md) §6, decisions 9–10. Test-only. |
| 2026-12-13 | `methods/two-proportion-statistic` | C1.9 | Implemented: `foe/stats/score.py` (skewness-corrected score of Laud 2017, eq. 3 by the quadratic of Appendix A.5 in a cancellation-free form; two-sample at θ₀ = 0 with the pooled rate and N/(N − 1), one-sample per Appendix A.4); `GSDEngine` uses it as `z_score` for both designs; `sparse_conversions` on group-sequential trajectories when the last look is sparse. Decisions in the [derivation note](derivations/two-proportion-skewness.md) §9. Calibration: all 432 two-sample cells pass, the expected-failure lists are gone; 108 one-sample cells added, six (20 visitors a day, "less") non-strict expected failures; exact one-sample rates (note §5) show a whole-number swing around alpha that the correction does not remove, so the one-sample claim is stated per band of expected conversions. `tests/test_score_statistic.py`; R notebook 10 (base R: `uniroot` on eq. 3, `optimize` for the restricted estimate, exact enumeration, four-look two-sample simulation, exact four-look one-sample rates). Changelog: `fixed` fragment. |
| 2026-12-13 | `calibration/gsd` | C1.3 (group-sequential), C1.9 | Implemented: group-sequential cells in `tests/calibration/test_gsd.py` (12 normal-data cells, exactly α; 432 binomial cells, at most α; base rate, visitors, days, spending function, alternative, split, challengers); the C1.8 false-positive checks moved there. The binomial cells with a 1:4 split find a defect: the pooled z exceeds α for one-sided tests in favour of the smaller arm (up to 12.4% at 5%), confirmed in base R (exact enumeration at one look, quadrature boundaries plus simulation at four). New item C1.9; its cells are expected failures: 24 strict (clearly over the tolerance) and 102 not strict (near it, where NumPy versions draw differently). Known-issue note in the `GSDEngine` docstring. |
| 2026-12-13 | `calibration/msprt` | C1.3 (mSPRT) | Implemented: calibration suite in `tests/calibration/` (marker `calibration`, claims "at most" / "exactly" / reference, 4 MC SE, seeds from cell ids plus `FOE_CALIBRATION_SEED`, JSON report via `--calibration-report` for A10) and 252 mSPRT cells. False positives 0.0–2.3% at a nominal 5% (conservative; nothing to fix); futility error at the MDE 0%, but up to 40% at a quarter of the MDE, so the `loser` conclusion no longer says a positive impact is "highly unlikely" (`fixed` fragment). Source checked at tier 1 (arXiv version, three authors); the lower boundary has no source. C1.3 for every existing engine, then C1.7, before A4b. [Design note](design/calibration-gate.md). |
| 2026-12-13 | `release/3.0.0` | Release | Version 3.0.0: every result is a model (A4a; `schema_version` stays "1"), Python 3.10 dropped, numpy / scipy / pandas floors raised to 2.3.1 / 1.15.3 / 2.3.0. Changelog built from three fragments with a summary paragraph. Next: A4b (`analyze()`, additive, 3.1.0). |
| 2026-12-13 | `build/dependency-floors` | Setup | Dependency floors raised for 3.0.0: numpy >= 2.3.1, scipy >= 1.15.3, pandas >= 2.3.0 (were 1.21 / 1.7 / 1.3, untested). The consumer-pins CI job becomes the minimum-versions job (`.github/minimum-versions.txt`, kept equal to the floors by `tests/test_dependency_floors.py`). `docs/stability.md`: floors are tested and rise only in a major release. |
| 2026-12-13 | `contract/result-models` | A4a | Every result is a model (breaking, 3.0.0). The five dict results become `FoeModel`s with the same fields (`foe/core/models/rows.py`); `schema_version` stays "1" (no JSON shape breaks). The sequential and group-sequential DataFrames become one `SequentialTrajectory` / `GroupSequentialTrajectory` per challenger with a look per date, `to_frame()` / `to_arrays()`, renamed columns and `analysis_settings` (new fields `tau`, `type_ii_error`, `max_visitors`, `spending_function`, `baseline_rate`; `input_hash` over the looks). Bad input raises instead of returning an empty frame. Migration table in `docs/stability.md`. |
| 2026-12-13 | `build/drop-python-3.10` | Setup | Python 3.10 dropped for 3.0.0 (`requires-python >=3.11`; unit tests on 3.11–3.14; format, lint and pull-request jobs on 3.11). New CI job on the downstream consumer's pinned numpy / scipy / pandas (`.github/consumer-pins.txt`). `docs/stability.md`: when a Python version is dropped. |
| 2026-12-13 | `release/2.4.0` | Release | Version 2.4.0: C1.8 (group-sequential boundaries fixed, one-sided group-sequential tests). Advance notice that 3.0.0 drops Python 3.10. |
| 2026-12-13 | `ci/python-3.14` | CI | Unit tests also run on Python 3.14. Python 3.10 is dropped in 3.0.0 (planned with A4). |
| 2026-12-13 | `methods/gsd-boundaries` | C1.8 | Implemented, with one-sided tests (`alternative`) and a base R oracle: `foe/stats/group_sequential.py` (error-spending boundaries by recursion on a Simpson grid), `GSDEngine` (published two-sided O'Brien–Fleming-type spending, Šidák across challengers, information n₁n₀/(n₁+n₀), 0.1% minimum growth per look, final look and stopping rules). `tests/test_gsd_boundaries.py` (45 tests, incl. calibration), R notebook 09 (117 checks). Changelog: `fixed` and `added` fragments. |
| 2026-12-13 | `docs/facade-and-gsd-notes` | C1.8 (note) | Derivation note for group-sequential boundaries: error spending by recursive integration (tier 2: Kim & Tsiatis 2020, Lewis 2023, Reboussin et al. 1996), the published two-sided O'Brien–Fleming-type function, Šidák across challengers, final-look and stopping rules. Audit adds two defects (non-standard two-sided O'Brien–Fleming-type function; no correction across challengers: 12.4% for three). A prototype reproduces the published tables to 0.0001. C1.8 moved before A4. Seven decisions for the maintainer. |
| 2026-12-13 | `contract/analyze-facade` | A4 (note), C1.8 | Design note for the facade: trajectory and dict results become models (breaking, 3.0.0), then an additive `analyze()` returning one `AnalysisResult` (SRM plus one method). Seven decisions for the maintainer. New item C1.8: group-sequential `status` uses the cumulative alpha spent at every look (up to 12% false positives at a nominal 5% in simulation); done before A4 and released as a 2.x fix. |
| 2026-12-13 | `release/2.3.0` | Release | Version 2.3.0: A5 (settings echo, input hash, `look_id`, `fixed_horizon_peeking`, per-call Bayesian seed). First release built from `changes/` fragments. |
| 2026-12-13 | `contract/settings-echo` | Workflow, C1.7 | Conventional PR titles and changelog fragments in `changes/` (`tools/changelog.py`: check and build; CI workflow on every pull request; `tests/test_changelog.py`). The A5 changelog entry moved into two fragments. New item C1.7: calibrated Bayesian probabilities and conclusion texts tested against their fields; added to stage 3 after C1.3 and to A10. |
| 2026-12-13 | `contract/settings-echo` | A5 | Implemented: `AnalysisSettings` on five result models and five dict results, a data-only `input_hash` (format 1, pinned by test vectors), `look_id` on `ExperimentInput`, `run_lin_adjustment` and `run_comparison_suite`, the `fixed_horizon_peeking` flag, a per-call Bayesian `seed`, `foe_version`. Seeded Bayesian draws change once (changelog). |
| 2026-12-13 | `contract/settings-echo` | A5 (note) | Design note for the settings echo: one flat `AnalysisSettings` on every experiment result, a data-only `input_hash` (labels and names excluded, float64 table with a JSON header), a per-call Bayesian seed, `look_id` adding `fixed_horizon_peeking` to fixed-horizon results. Fields for later items (τ, folds, ROPE, margin, estimand, plan hash) arrive with them. Six decisions for the maintainer. |
| 2026-12-13 | `docs/readme-2.2` | Docs | README brought up to 2.2.0: docs-site links, a section on risk flags, JSON and schemas, relative-lift intervals and decision risk in the pillars, the current file tree, install pinned to a release tag. Removed two claims the code does not support (Simpson's-paradox protection, a combined Bayesian-frequentist verdict). |
| 2026-12-13 | `chore/remove-poetry-lock` | Setup | Removed the unused `poetry.lock`: the build uses setuptools and the lock was last updated in #8 (it still listed statsmodels and patsy). |
| 2026-12-12 | `release/2.2.0` | Release | Version 2.2.0: C1.5, A1, A3 and the documentation and fixes since 2.1.0. Changelog split into version sections (2.2.0, 2.1.0). |
| 2026-12-12 | `contract/schemas` | A3 | Implemented: `FoeModel` base with non-finite values as JSON strings, `foe.schemas` (41 schemas, `to_json` / `from_json`), committed snapshot in `docs/schemas/` with a contract-level test, `schema_version` "1", `TypedDict`s for the dict results, `docs/stability.md`. `pydantic>=2.8`. |
| 2026-12-12 | `contract/schemas` | A3 (note) | Design note for schemas and versioning: non-finite values as JSON strings, `foe.schemas` with a committed snapshot, `TypedDict` schemas for the five dict results, one `schema_version`, `docs/stability.md`. Five decisions for the maintainer. |
| 2026-12-12 | `contract/risk-flags` | A1 | Implemented: `RiskFlag` and `GATING_FLAGS` in `foe.core.models`, `risk_flags` on five result models and five dict results, 17 codes, user-facing page `docs/risk-flags.md` (checked by a test). |
| 2026-12-12 | `contract/risk-flags` | A1 (note) | Design note for structured risk flags: one `RiskFlag` enum with fixed severities, 17 codes with detectors today, mapping of the existing warning texts, codes reserved for later items. Five decisions for the maintainer. Also a missed tool reference in `foe/continuous/paths.py`. |
| 2026-12-12 | `docs/neutral-references` | Rule 2 | Removed other tools as references from docstrings, comments, the changelog, the README and the design notes; cited the literature instead (Wilson 1927, Newcombe 1998, McCullagh & Nelder 1989, Kramer 1956, Benjamini & Hochberg 1995). FOE's own current and removed dependencies are still named where the text is about FOE's dependency list. Tests and `r_validation/` keep their oracle names. |
| 2026-12-12 | `methods/relative-lift-intervals` | C1.5, A1, A3 | Kept the change additive: `warning` no longer mentions relative intervals, and the forest-plot caption keeps its old wording (only the % level follows `alpha`). Missing or unbounded intervals are added to A1 as flags; JSON encoding of infinite bounds is added to A3 (a test pins today's `null`). Katz log-ratio interval: still one open source. |
| 2026-12-12 | `methods/relative-lift-intervals` | C1.5 | Implemented: `ci_relative` / `ci_relative_method` on frequentist and Boschloo results and Lin's adjustment (Fieller; MOVER with Wilson limits for Boschloo and degenerate counts). R check in notebook 08 (55 checks, base R), calibration test, forest plot takes relative intervals. |
| 2026-12-12 | `setup/ground-rules-roadmap-relative-lift` | All, C1.5 | Two-tier source rule (rule 3): primary source when free, otherwise two independent open sources; nothing is bought. Reading list marks Paywalled instead of Buy; to-buy table removed. C1.5's Fieller interval meets tier 2; the log-ratio option is deferred until a second open source. |
| 2026-12-12 | `setup/ground-rules-roadmap-relative-lift` | All | Reading list: primary sources per item, with access (open or buy), and a to-buy list per stage. |
| 2026-12-12 | `setup/ground-rules-roadmap-relative-lift` | C1.5 (note) | Deng et al. (2018) added to the literature check; its Fieller centre for independent arms differs from the quadratic's (to confirm against the published version). Low-count and log-normal simulation added; both join the calibration grid. |
| 2026-12-12 | `setup/ground-rules-roadmap-relative-lift` | C1.5 (note) | Derivation note checked against open literature (Franz 2007; Zou & Donner 2008 full text): formulas agree; the zero-count fallback reopened. Papers to buy added to the maintainer to-do. |
| 2026-12-12 | `setup/ground-rules-roadmap-relative-lift` | Setup, C1.5 (note) | This roadmap replaces the gap analysis; C1.5 audit and derivation note, awaiting review. |
