# Settings echo and input hash (roadmap item A5)

Status: **implemented.** The maintainer signed off on 2026-12-13 with the recommendation for each
decision in §9. The user-facing description is in [Stability and JSON](../../stability.md#analysis_settings).
Settled during implementation:

- Dict results hold `analysis_settings` as a plain JSON-ready dict; their `TypedDict`s type the key
  so that `foe.schemas.from_json` validates it as `AnalysisSettings` and returns it as a dict again.
- Numeric columns are read as the engines read them: a value that is not a number counts as
  missing in the hash.
- `AnalysisUnit` and `ContinuousApproach` moved to `foe/core/models/continuous_options.py` (still
  exported from `foe.core.models`), so that the settings model can use them without an import
  cycle.
- The FOE version comes from `foe/core/version.py`; a test keeps it equal to `pyproject.toml`.
- One Bayesian test used counts so extreme that `prob_beat_control` was 1.0 under both priors and
  only passed on a lucky draw; it now uses a +30% lift (50 vs 65 conversions).

## 1. Goal

A result cannot say how it was computed. The alpha a comparison was tested at, whether it was
Šidák-adjusted, the priors and number of Monte Carlo draws behind a Bayesian probability, and the
variance factor φ that scaled a standard error all live only in the call that produced the result.
Once the result is stored, queued or handed to another program, they are lost. Nothing ties a
result to the data it came from either. Two results cannot be checked for coming from the same
counts, and a stored result cannot be matched to a later re-run.

A5 adds one `analysis_settings` object to every experiment result with three parts:

1. **The settings echo:** every setting that changes a number, as the engine actually used it
   (defaults filled in, alpha after correction).
2. **`input_hash`:** a deterministic SHA-256 fingerprint of the data, independent of variant labels
   and column names.
3. **`look_id`:** an optional caller-chosen identifier for this look at the data. A fixed-horizon
   test analysed with a `look_id` gets the reserved diagnostic flag `fixed_horizon_peeking`
   (A1 design note §5).

Later items build on it. A6 compares settings and hashes across looks to detect a changed plan. A4
holds a single `analysis_settings` for the whole analysis. A2 cites it as the basis of a
recommendation.

## 2. Today

- **Settings live in four places:** on `ExperimentInput` (`confidence_level`, `alternative`,
  `reduction_factor`), as function arguments (`alpha` for Lin, SRM and interaction; `beta_prior`,
  `lift_prior` and `n_samples` for Bayesian; `power` and `prior` for decision risk), on
  `ContinuousMetricConfig`, and as built-in defaults (Šidák for 3+ arms, the uniform Beta(1, 1)
  prior).
- **Echoed today, unevenly:** `BoschlooResult.alpha` (after Šidák), `BayesianResult.prior_alphas` /
  `prior_betas` / `n_samples`, and `DecisionRiskResult.alpha` / `power` / `prior`.
  `FrequentistResult` echoes none of them.
- **Seed.** `BayesianEngine(seed)` creates one random generator, which every later call on that
  engine draws from. A seed therefore reproduces only the engine's first call, and an engine created
  without a seed reproduces nothing. Nothing echoes the seed.
- **No hash and no notion of a look.** Sequential and group-sequential results are DataFrames (A4
  turns them into models), so they have no field to hold settings.

## 3. `AnalysisSettings`

One frozen model, `foe.core.models.AnalysisSettings`, and on every result in §7 a field:

```python
analysis_settings: Optional[AnalysisSettings] = None
```

FOE always fills it. The `None` default lets JSON written before A5 still validate, the same
approach `schema_version` takes (A3).

**One flat model.** Every field except the first three is optional. `null` means "does not apply
to this method", following the A3 encoding of `null`. A reader looks in one place and finds the
same name for the same setting in every method (`alpha` is always the family-wise level).

### Fields

| Field | Type | Meaning | Set by |
|---|---|---|---|
| `input_hash` | `str` | §4. 64 lowercase hex digits. | all |
| `foe_version` | `str` | FOE release that computed the result, e.g. `"2.3.0"`. | all |
| `look_id` | `Optional[str]` | §6. The caller's identifier for this look, echoed unchanged. | all that accept it |
| `alpha` | `Optional[float]` | Significance level as given (family-wise, before correction). | every test |
| `alpha_per_comparison` | `Optional[float]` | The level each comparison was decided at, after `correction`. | every test |
| `correction` | `Optional[Correction]` | `"none"`, `"sidak"` or `"benjamini_hochberg"`: how `alpha_per_comparison` follows from `alpha`. | every test |
| `alternative` | `Optional[AlternativeHypothesis]` | Direction tested. | frequentist, Boschloo, Lin, decision risk |
| `reduction_factor` | `Optional[float]` | Variance factor φ. | frequentist |
| `beta_prior` | `Optional[BetaPriorSettings]` | `{alpha, beta}` of every arm's Beta prior. | Bayesian |
| `lift_prior` | `Optional[LiftPriorSettings]` | `{mean_log_lift, std_log_lift}`, or `null` without a lift prior. | Bayesian |
| `n_samples` | `Optional[int]` | Monte Carlo draws. | Bayesian |
| `seed` | `Optional[int]` | §5. The seed that reproduces this call. | Bayesian |
| `power` | `Optional[float]` | Planned power at the MDE. | decision risk |
| `prior_probability` | `Optional[float]` | P(H1). | decision risk |
| `expected_ratio` | `Optional[List[float]]` | Expected allocation weights. | SRM |
| `approach`, `unit` | enums | `ContinuousMetricConfig.approach` / `.unit`. | continuous |
| `count_max_unique`, `count_max_unique_ratio`, `zero_inflation_threshold` | numbers | The continuous engine's routing thresholds. | continuous |

Notes on the table:

- **Correction per method today:** Šidák for frequentist, Boschloo and Lin with 3+ arms, `"none"`
  with 2 arms; Benjamini–Hochberg for the pairwise interaction screen; `"none"` for the interaction
  model, SRM and decision risk. For the continuous engine `correction` describes the global test
  (`"none"`). Post-hoc adjustments stay on each pairwise row, where `adjustment` already records
  them.
- **Not echoed:** variant labels, column names (`kpi`, `group_col`, `variant_col`) and
  `control_label`. These name the data, they do not change a number, and results already carry
  them as `variant_label` / `control_label`. `biz_case` is not echoed either: it is input to the
  monetary projection, and `BayesianResult` already carries it.
- **Existing fields stay.** `BoschlooResult.alpha`, `BayesianResult.prior_alphas` and the others
  keep their values. Removing them is a major-version question for A4.

### Fields deferred to their items

The roadmap lists more settings than FOE has today. Following A1's rule (a code enters with the
check that sets it), each of these is added, as an optional field (an additive, minor-release
change), together with the item that gives it a value:

| Field | Arrives with |
|---|---|
| `tau`, `plan_hash` | A4 / A6 (sequential and group-sequential results become models; a plan object exists) |
| `folds`, `cross_fitting` | C3.2 / C3.3 (first cross-fitted estimator) |
| `rope` | B4 |
| `margin` | C2.3 (equivalence and non-inferiority) |
| `estimand` | A4 for experiments, Part C for observational designs |

## 4. `input_hash`

A SHA-256 fingerprint of the data a call analysed, so that:

- two results with equal hashes come from the same numbers, whatever the variants were called (a
  frequentist and a Bayesian result on one `ExperimentInput` share a hash);
- a stored result can be matched to a re-run, and A6 can tell a new look from a replayed one.

**Scope: data only.** The hash covers the data. Settings are not hashed: they appear in the clear in
the same object, so comparing them needs no hash (§9, question 2).

**Labels and names excluded.** Variant labels become arm indices in the engine's arm order (control
first). Column names become fixed roles (`arm`, `outcome`, `covariate`, `segment`, `test`).
Renaming a variant or a column therefore leaves the hash unchanged. Swapping which arm is the
control changes it, because the arm order is part of the data the engine analyses.

### Canonical form

Every input is reduced to one table of float64 values plus a small JSON header:

1. **Columns**, in a fixed order per entry point (below). Numeric columns become float64, so `1` and
   `1.0` hash alike, and booleans become 0/1. Arm and test columns hold their category code: the
   arm index, as defined above. Other category columns (SRM segment dimensions) hold their code in
   sorted order of their values, and the sorted values go in the header. Segment names are data;
   variant labels are not.
2. **Rows.** Row-level data (DataFrames) are sorted lexicographically, because no FOE result depends
   on row order. Aggregated inputs keep arm order (each row is one arm).
3. **Values.** Every NaN becomes the one canonical NaN, and -0.0 becomes 0.0. Rows the engine would
   drop for missing values are kept: the hash describes what came in.
4. **Bytes.** The header is UTF-8 JSON with sorted keys and no whitespace:
   `{"columns":[{"role":"arm"},{"role":"outcome"}],"format":1,"rows":n,"sorted":true}`. It is
   followed by one zero byte, then the table in row-major little-endian float64 order. The hash is
   the SHA-256 of those bytes.

| Entry point | Columns |
|---|---|
| `ExperimentInput` (frequentist, Boschloo, Bayesian) | `visitors`, `conversions`; one row per arm |
| `run_lin_adjustment` | `arm`, `outcome`, `covariate` |
| `run_comparison_suite` | `arm`, `outcome` |
| `SRMEngine.calculate_chi_squared` | `observed`; one row per arm |
| `SRMEngine.diagnose_segments` | `arm`, one `segment` per dimension |
| `InteractionEngine` (both) | one `test` per test column, `conversions`, `visitors` |
| `assess_risk` | `p_value`; one row |

A binary table rather than canonical JSON keeps hashing fast on row-level data with millions of
rows. A JSON encoding of every value would be easier to recompute outside Python but much slower
(§9, question 3). The format is documented in `docs/stability.md`. A test pins it with fixed input
and expected-hash pairs, and the format changes only in a major release (the `format` key makes
the change visible).

## 5. Seed

A seed is only worth echoing if it reproduces the call it came with. Proposed for
`BayesianEngine.run_probability_analysis`:

- a new argument `seed: Optional[int] = None`;
- when it is given, the call draws from `np.random.default_rng(seed)`;
- when it is not, the call first draws a seed from the engine's own generator (seeded or not, as
  today), then proceeds as if that seed had been passed;
- either way, `analysis_settings.seed` holds the seed used. Passing that value back reproduces the
  result exactly, on any engine instance.

An engine created with a fixed seed stays deterministic: the same sequence of calls gives the same
results. The draws differ from today's, though, because each call now uses its own generator. That
is a one-time change in the numbers of seeded Bayesian runs, to be listed in the changelog. Callers
who pin exact Bayesian numbers to a seed will see it.

`simulate_uplift_distributions` and `run_monetary_projection` keep using the engine's generator.
Their outputs are arrays and plain dicts outside the result contract, so they have no settings
field. `run_vectorized_bootstrap_power` already takes a `random_state` argument and returns a
number.

## 6. `look_id` and `fixed_horizon_peeking`

- **Input.** `ExperimentInput.look_id: Optional[str] = None` covers frequentist, Boschloo and
  Bayesian, and cloud callers send it in the same payload. `run_lin_adjustment` and
  `run_comparison_suite` get a keyword argument `look_id=None`. FOE does not interpret the string
  (a date, `"look-3"`, a run id); it only echoes it. A6 gives it meaning across looks.
- **Flag.** A `look_id` on a fixed-horizon comparison means the caller is analysing the data more
  than once, and a fixed-horizon p-value is not valid under repeated looks. These results get the
  new diagnostic code `fixed_horizon_peeking`: `FrequentistResult`, `BoschlooResult`, Lin rows and
  `ContinuousMetricResult`. Its documented remedy is to use the sequential or group-sequential
  engine, or to drop `look_id` for the single pre-planned analysis.
- **Not flagged:** Bayesian results (repeated Bayesian looks are A6's `bayesian_repeated_looks`), SRM
  (routinely checked at every look by design) and the interaction engine.
- **Severity:** diagnostic, as A1 reserved it. The result stands as a description of the data, but
  its p-value and interval no longer carry their nominal error rate.

## 7. Which results get `analysis_settings`

The same results that carry `risk_flags` (A1 §6):

- models: `FrequentistResult`, `BoschlooResult`, `BayesianResult`, `ContinuousMetricResult`,
  `DecisionRiskResult`;
- dict results: an `"analysis_settings"` key holding the same object as a plain dict, in
  `LinAdjustmentRow`, `SrmCheck`, `SrmSegmentRow`, `InteractionTerm` and `InteractionScreenTerm`
  (the `TypedDict`s gain the key).

Not on `ForecastingResult`: forecasts are not inference results and have no `risk_flags` either.
Not on nested parts (`PairwiseComparisonResult`, `TwoPartResult`).

Entry points that return one result per challenger (or per segment, or per term) repeat the same
`analysis_settings` on each element. The objects are small, and A4's `AnalysisResult` holds a
single copy.

## 8. Compatibility and tests

**Compatibility.** Additive for Python and JSON readers, with one exception. Every result gains
`analysis_settings`, `ExperimentInput` gains `look_id`, two functions gain `look_id`, and the
Bayesian engine gains `seed`. Callers that compare a dict result's full key set see a new key, as
with `risk_flags`. The exception is seeded Bayesian draws (§5). Proposed release: 2.3.0, with the
seeded-draw change listed under *Changed*. `schema_version` stays `"1"`.

**Tests.**

- Every result in §7 carries `analysis_settings` with the documented fields filled, and `null`
  exactly where the method does not use a field.
- Echo is truthful: alpha after Šidák equals what decided `is_significant`, defaults appear filled
  in, and φ, the priors and `n_samples` match the call.
- `input_hash`: fixed vectors pin the format; renaming variants or columns and shuffling rows leave
  it unchanged; changing one value, or which arm is the control, changes it; frequentist, Boschloo
  and Bayesian on one input agree.
- Seed: re-running with the echoed seed reproduces a Bayesian result exactly, also on a fresh
  engine; an engine with a fixed seed stays deterministic over a sequence of calls.
- `look_id`: present → `fixed_horizon_peeking` on the four fixed-horizon results and on no others;
  absent → no flag.
- Schema snapshot (`docs/schemas/`) regenerated; `AnalysisSettings` exported and in
  `tests/test_public_api.py`; `docs/risk-flags.md` lists the new code.

No estimator changes, so no derivation note, oracle or calibration entry applies.

## 9. Decisions for the maintainer

1. **Shape.** Recommended: one flat `AnalysisSettings` model with optional fields, each new field
   added with the item that gives it a value (§3). Alternatives: one settings model per method
   family in a tagged union (tighter types, but more for readers to handle); or all roadmap fields
   now, unused ones always `null`.
2. **What `input_hash` covers.** Recommended: the data only, labels and names excluded; settings are
   echoed in the clear. Alternative: data and settings together, a cache key for the whole call,
   but then a frequentist and a Bayesian result on the same data no longer share a hash.
3. **Canonical form.** Recommended: the float64 table with a JSON header, rows sorted (§4).
   Alternative: canonical JSON of every value, easier to recompute in another language but slow on
   row-level data.
4. **Seed.** Recommended: a per-call seed, drawn and echoed when not given, at the cost of a
   one-time change in seeded Bayesian numbers (§5). Alternative: echo the engine's seed only, with
   no change in numbers, but the echoed value then reproduces only the first call on an engine.
5. **When `look_id` flags peeking.** Recommended: any `look_id` on a fixed-horizon result (§6).
   Alternative: also accept `final_look=True` to exempt the pre-planned final analysis. That is
   more permissive and still trusts the caller's word.
6. **`foe_version` in the echo.** Recommended: yes. With `input_hash`, the settings and the seed, it
   is what a caller needs to reproduce a result. Alternative: leave it out to keep the echo to
   settings only.
