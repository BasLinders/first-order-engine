# Roadmap

The plan of record for FOE's methods and result contract. **Every PR updates this document:** set
the status of the items it touches and add a row to the [progress log](#progress-log).

It replaces the methods gap analysis of November 2026. Every item from that analysis now sits in
Parts A–C below, marked ✱.

Status: ☐ open · ◐ in progress · ☑ done.

## 1. Goal and context

**Goal.** FOE aims to be the most trustworthy inference engine for A/B/n testing and causal
inference, ML-based methods included. "Most trustworthy" means every number is calibrated, validated
against an independent implementation, comes with diagnostics that gate the conclusion, and is
honest about its uncertainty. FOE competes on integration and rigour, not on implementing every
estimator in existence.

**Context.** FOE is a pure Python library (Pydantic models, NumPy). The only I/O is the opt-in
`foe.data` (BigQuery/GA4), which no stats engine imports. The downstream consumer pins FOE to a
commit.

Two kinds of gap motivate this plan:

- **The result contract.** Results are Pydantic lists, pandas DataFrames or dicts, and the verdict
  is prose (`conclusion: str`). An automated caller has nothing structured to act on (Part A).
- **Missing methods**, for experiments (Part B) and for causal inference beyond the randomized
  A/B test (Part C).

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
3. **Derivation note first** in `docs/dev/derivations/`, reviewed by the maintainer against the
   paper before implementation starts.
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

### A1. Structured risk flags ☐

- A `RiskFlag` str-enum and a `risk_flags: list[RiskFlag]` field, always present on every result.
- **Gating flags:** `srm_detected`, `stratum_srm_detected`, `duplicate_units`, `cross_arm_units`,
  `covariate_imbalance`, `covariate_leakage_suspected`, `blank_outcome_imbalance`,
  `state_mismatch`, plus the gating flags from Part C.
- **Diagnostic flags:** `sparse_conversions`, `heavy_tailed_revenue`, `fixed_horizon_peeking`,
  `control_inferred`, `insufficient_variance`, `subgroup_interaction_detected`,
  `methods_disagree`, `prior_sensitive`.
- The existing free-text `warning` / `warnings` map onto flags; the text stays for humans.
- FOE's own strengths become flags too: a high false-positive risk at the observed p; the negative
  binomial dispersion gate.

### A2. Machine-readable recommendation, opt-in ☐

- `recommendation: None | Recommendation`, default `None`.
- `action` ∈ {`ship_<variant>`, `continue_collecting_data`, `do_not_ship`, `stop_and_rollback`,
  `investigate_data_quality`}.
- `rationale`, and `evidence` with a `kind` (`p_value`, `always_valid_p_value`,
  `repeated_p_value`, `probability_beats_control`, `relative_ci_low`, `rule`) and a `value`.
- Any gating flag forces `investigate_data_quality`, or the matching causal gate.

### A3. Schemas and versioning ☐

- A JSON schema for every input, output, state and plan model, exported from one place (e.g.
  `foe.schemas.all_schemas()`).
- `schema_version: "1"` on every top-level result.
- `docs/stability.md`: field names and flag codes change only in a major version.

### A4. One `analyze()` facade for experiments ☐

- Runs SRM, then the chosen method (fixed / sequential / group-sequential / Bayesian), then
  guardrails and secondary metrics.
- Returns one `AnalysisResult`: `srm`, `comparisons`, `bayesian_arms`, `guardrails`,
  `risk_flags`, `recommendation`, `analysis_settings`, available as JSON and as NumPy arrays.
- The sequential and group-sequential DataFrame outputs become models.
- Phase C adds a parallel `estimate()` facade for observational designs, on the same contract.

### A5. Settings echo ☐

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

### A7. Dry run and A/A checks ☐

- `validate_only=True`: check inputs and SRM, run no inference.
- `aa_check()` on pre-period data: SRM, covariate balance, null preservation.
- Optional resampling over N random reassignments to estimate the empirical false-positive rate
  (Wilson CI, exact binomial test).

### A8. Unit-level integrity on row-level input ☐

- A unit-id column raises `duplicate_units`, `cross_arm_units` and `blank_unit_ids`.
- A 2×K chi-square on blank-outcome rates across arms raises `blank_outcome_imbalance`.

### A9. Agent skill ☐

`skills/foe/SKILL.md` plus `references/*.md`, loaded on demand: the workflow (data-quality gates
first), choosing a method and estimand, reading flags and evidence kinds, sharp edges. Written last
and updated after each phase.

### A10. Validation page ☐

`docs/validation.md`, generated from the calibration suite (C1.3): false-positive rate and coverage
per method, including a fixed-horizon test checked at every look.

## 5. Part B — Statistical methods

### B1 ✱. Ratio metrics with the delta method ☐

- AOV, revenue per session, CTR; from row-level data or the five sufficient sums.
- The same SE doubles as the cluster-robust SE.
- Today `AnalysisUnit.PER_TRANSACTION` treats orders as independent, so its SEs are too small.

### B2 ✱. Sequential and group-sequential tests for continuous and ratio metrics ☐

- Today the sequential test (`foe/sequential/engine.py`) and the group-sequential design use only a
  pooled binomial variance.
- A normal-mixture sequential test on the mean difference (Welch variance), with optional
  regression adjustment.
- A Bayesian model for continuous metrics with a Normal-Inverse-Gamma prior.

### B3 ✱. Metric roles and corrections ☐

- Primary, secondary and guardrail metrics, with Holm, BH or e-BH across metrics.
  `foe/stats/multiple_testing.py` already has BH; only the interaction screen uses it.
- Guardrails as threshold or non-inferiority tests (reusing `foe/frequentist/confidence.py`).
- Guardrail outcome `regressed` / `non_inferior` / `inconclusive`, plus `guardrail_inconclusive`.
- Gatekeeping continues in C2.2.

### B4. Region of practical equivalence ☐

- Minimum meaningful lift, absolute or relative.
- `rope_status` (`above_rope` / `inside` / `inconclusive`), used by the recommendation.
- Not a fix for the winner's curse (C7.2).

### B5 ✱. CUPED with several covariates, and CUPAC ☐

- Several covariates plus an external prediction column; K-fold cross-fitting; a missing-value
  indicator.
- Gating flags: `covariate_imbalance` (a covariate differs across arms at p < 0.001);
  `covariate_leakage_suspected` (a covariate equals the outcome, or R² ≥ 0.99).
- Extends `foe/frequentist/adjustment.py`. Lands as C3.1.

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
| C1.1 | **One primary analysis**, named before data is seen. The other engines are reported as sensitivity checks, and `methods_disagree` is flagged when their conclusions differ. | ☐ |
| C1.2 | **Pre-registered analysis plan object**: metrics and roles, estimand, method, alpha, MDE, correction, looks, planned n, covariates. Hashed; each analysis checks itself against the plan and flags `metric_added_post_hoc`, `alpha_changed`, `stopped_before_plan`, `covariates_changed`. | ☐ |
| C1.3 | **Calibration as a CI gate**: Monte Carlo false-positive rate and coverage for every estimator on a fixed grid (base rates, n, splits, tail heaviness). The build fails outside tolerance. Feeds A10. | ☐ |
| C1.4 | **Property-based tests**: scale and shift invariance, invariance to relabelling arms, degenerate and extreme inputs (0%, 100%, n = 2, values around 1e12). | ☐ |
| C1.5 | **Relative-lift intervals.** FOE reports relative lift as a point only; dividing `ci_diff` by the control rate undercovers for gains (91% at +30%, 83% at +100%). Fieller and log-ratio intervals wherever a relative lift is reported. [Derivation note](derivations/relative-lift-intervals.md). | ◐ |
| C1.6 | **Worked case library**: published textbook and paper examples reproduced as tests. | ☐ |

### C2. A/B/n inference completeness

| ID | Item | Status |
|---|---|---|
| C2.1 | **Dunnett's test** for many-to-one comparisons, replacing Šidák as the default across arms (Šidák is conservative because the comparisons share a control). | ☐ |
| C2.2 | **Hierarchical testing**: fixed-sequence and gatekeeping from primary to secondary to exploratory metrics. | ☐ |
| C2.3 | **Equivalence (TOST)** next to non-inferiority. | ☐ |
| C2.4 | **Non-compliance (CACE/LATE)**: assignment as the instrument, Wald/2SLS with robust SE, weak-instrument diagnostics; covers "assigned but never exposed". | ☐ |
| C2.5 | **Triggered analysis and dilution**: the effect among triggered users and the site-wide effect with correct variance; `trigger_imbalance` (gating) when triggering rates differ across arms. | ☐ |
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
| C3.1 ✱ | **Generalised regression adjustment**: many covariates, HC2/HC3, Lin's interacted form. Supersedes single-covariate CUPED (absorbs B5). | ☐ |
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
| 1. Setup | This roadmap, then C1.5 | ◐ |
| 2. Contract | A1 → A3 → A5 → A4 → A2 | ☐ |
| 3. Trust | C1.3 → C1.1 → C1.2 → C1.4 → C1.6 | ☐ |
| 4. A/B core | B1 → B2 → B3 + B4 → C2.1 → C2.2 → C2.4 → C2.5 | ☐ |
| 5. Variance reduction | B5/C3.1 → C3.2 → C3.3 | ☐ |
| 6. Looks and data quality | A6, A7, A8, A10 | ☐ |
| 7. A/B breadth | C2.3, C2.6–C2.12, B6–B8, B10 | ☐ |
| 8. Quasi-experimental | C4.1 → C4.2 → C4.3 → C6 → C4.6 → C4.4 → C4.5 | ☐ |
| 9. Heterogeneous effects | C5.2 → C5.1 → C5.3 → C5.4 → C5.5 | ☐ |
| 10. Learning across experiments | C7.1 → C7.2 → C7.3 → C7.5 → C7.4 | ☐ |
| 11. Agent skill | A9, last, then updated after each stage | ☐ |

## 9. Done means

For every item:

- A derivation note in `docs/dev/derivations/`, reviewed against the primary source, which the
  docstring cites.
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

## 10. Maintainer to-do

Actions only the maintainer can take. Tick them off here; the item they unblock is in brackets.

- [ ] **Buy Fieller (1954)**, doi:10.1111/j.2517-6161.1954.tb00159.x (JSTOR 2984043), with work
      funds, and check the derivation note's §3.1 against it. [C1.5]
- [ ] **Buy Katz et al. (1978)**, doi:10.2307/2530610, with work funds, and check the derivation
      note's §3.2 against it. [C1.5]
- [ ] Review the [relative-lift derivation note](derivations/relative-lift-intervals.md), §7 in
      particular. [C1.5]

## 11. Progress log { #progress-log }

One row per PR, newest first.

| Date | Branch | Items | What changed |
|---|---|---|---|
| 2026-12-12 | `setup/ground-rules-roadmap-relative-lift` | C1.5 (note) | Deng et al. (2018) added to the literature check; its Fieller centre for independent arms differs from the quadratic's (to confirm against the published version). Low-count and log-normal simulation added; both join the calibration grid. |
| 2026-12-12 | `setup/ground-rules-roadmap-relative-lift` | C1.5 (note) | Derivation note checked against open literature (Franz 2007; Zou & Donner 2008 full text): formulas agree; the zero-count fallback reopened. Papers to buy added to the maintainer to-do. |
| 2026-12-12 | `setup/ground-rules-roadmap-relative-lift` | Setup, C1.5 (note) | This roadmap replaces the gap analysis; C1.5 audit and derivation note, awaiting review. |
