# Stability and JSON

What FOE promises between releases, and how its results are written as JSON.

## What is public

- **Package-level names**: what each package exports in its `__all__` (see the
  [API reference](reference/index.md)). Modules inside a package are an implementation detail.
- **Result fields**: the fields of every result model in `foe.core.models`. Since FOE 3.0 every
  result is a model: the row results (`LinAdjustmentRow`, `MLAdjustmentRow`, `SrmCheck`, `SrmSegmentRow`,
  `InteractionTerm`, `InteractionScreenTerm`) and the trajectories (`SequentialTrajectory`,
  `GroupSequentialTrajectory`, and for means and ratio metrics `SequentialMeanTrajectory`,
  `GroupSequentialMeanTrajectory`) included.
- **Risk-flag codes** and their severities ([Risk flags](risk-flags.md)).
- **Recommendation codes**: the `RecommendedAction` and `EvidenceKind` values of
  `AnalysisResult.recommendation`, under the same rules as risk-flag codes. A change to a decision
  rule raises the recommendation's `rule_version` and is listed in the changelog.
- **`analysis_settings`**: its field names, and the `input_hash` format described below.
- **JSON schemas**: `foe.schemas.all_schemas()`, with a committed copy of each schema in
  `docs/schemas/<Name>.json` in the repository. The docs site serves them at
  `schemas/<Name>.json` under its root, so a service can fetch them by URL.

## What each release may change

| Release | May change |
|---|---|
| Major (3.0.0) | Anything public: a field, key, name or flag code removed or renamed, a type or meaning changed. `schema_version` goes up when an output schema breaks. |
| Minor (2.2.0) | Additions only: a new field, key, function, flag code or optional input. Existing readers keep working. |
| Patch (2.1.1) | Fixes that keep every name, field and type. |

Not covered by these promises:

- **Text meant for people**: `conclusion`, `warning`, `warnings`, `fit_warnings`, a
  recommendation's `rationale` and the like can be reworded in a minor release. Programs should read the fields and `risk_flags`, not the text.
- **Numbers after a method fix**: when a statistical method is corrected, results change in the
  release that fixes it. The changelog says what changed and why.

## Supported Python versions

FOE supports the Python versions that are still maintained upstream, from 3.11 on, and CI tests
each of them. A Python version is dropped only in a major release, only after it has reached its
end of life, and the release before announces it.

The lowest supported numpy, scipy and pandas are the floors in `pyproject.toml` (numpy 2.3.1,
scipy 1.15.3, pandas 2.3.0 since FOE 3.0). CI runs the test suite on exactly those versions as
well as on the newest ones. Floors go up only in a major release.

## `schema_version`

Every top-level result carries `schema_version`, currently `"1"`: `FrequentistResult`,
`BoschlooResult`, `BayesianResult`, `ContinuousMetricResult`, `DecisionRiskResult`,
`ForecastingResult`, each row result and each trajectory. It is one version for the whole result contract. It
changes only with a breaking change to an output schema, and only in a major release; additive
changes keep it. JSON written before the field existed validates as `"1"`.

## JSON encoding

JSON has no infinity or NaN, so FOE writes them as strings:

| Value | JSON | Meaning |
|---|---|---|
| `inf` / `-inf` | `"Infinity"` / `"-Infinity"` | a bound that does not exist: one side of a one-sided interval, or an unbounded `ci_relative` |
| `nan` | `"NaN"` | computed but undefined, e.g. the standard error of a term the data cannot estimate |
| `None` | `null` | not computed, or not applicable |

The schemas describe every number as a number or one of these three strings.

- **Models**: `model_dump_json()` writes this encoding, and `model_validate_json()` reads it back
  into an equal model.
- **Lists of results**: use `foe.schemas.to_json(value)`, not `json.dumps`, which cannot
  serialize models and would write bare `Infinity` and `NaN` (not valid JSON). `foe.schemas.from_json(name, text)` validates
  the JSON back into the named type, or a list of it.
- **`model_dump(mode="json")`** returns a Python dict that still holds `inf` and `nan` as floats
  (a Pydantic detail). Serialize it with `to_json`, or call `model_dump_json()` directly.
- **NumPy output** keeps `np.inf` and `np.nan`.

```python
from foe import schemas
from foe.core.models import ExperimentInput
from foe.frequentist import FrequentistEngine

results = FrequentistEngine.run_synthesis(
    ExperimentInput(visitors=[10_000, 10_000], conversions=[300, 345], alternative="greater")
)
text = schemas.to_json(results)          # ci_diff: [..., "Infinity"]
again = schemas.from_json("FrequentistResult", text)
assert again == results
```

## `analysis_settings` { #analysis_settings }

Every experiment result carries `analysis_settings` (`foe.core.models.AnalysisSettings`) as a
field. It records how the result was computed:

- **Settings as used:** defaults are filled in and alpha is given both before and after correction
  (`alpha`, `alpha_per_comparison`, `correction`), along with the alternative, φ, the priors,
  `n_samples`, the continuous engine's routing thresholds, the SRM `expected_ratio` (and
  `srm_alpha`, the level of the SRM check `analyze()` runs first), and the sequential settings (`tau`, `type_ii_error`, `max_visitors`, `spending_function`,
  `baseline_rate`). A field is `null` when the method does not use that setting. `plan_hash` is
  the SHA-256 of the analysis plan given to `analyze(plan=...)`, `null` without one. The
  cross-fitted adjustment adds `learner`, `folds`, `repeats` and its `seed`. Fields for
  later methods (margin, estimand) are added, as optional fields, when those methods
  arrive.
- **`seed`** (Bayesian): pass it back as `run_probability_analysis(..., seed=...)` to reproduce the
  result exactly, on any engine.
- **`look_id`:** your identifier for this look at the data, echoed unchanged. Set it on
  `ExperimentInput`, or pass it to `analyze`, `run_lin_adjustment`, `run_ml_adjustment`, `run_comparison_suite` and
  the two `process_test_trajectory` methods. A fixed-horizon result with a `look_id` gets the
  `fixed_horizon_peeking` flag; a sequential one does not.
- **`foe_version`:** the release that computed the result.
- **`input_hash`:** a fingerprint of the data, described below.

Together, `input_hash`, the settings, `seed` and `foe_version` are what you need to reproduce a
result. JSON written before `analysis_settings` existed validates with it as `null`.

### `input_hash`

`input_hash` is the SHA-256 of the data a call read, as 64 lowercase hex digits. It covers the
data only; the settings are listed in the clear next to it. Variant labels and column names never
enter the hash, so renaming a variant or a column leaves it unchanged. Changing a value, or which
arm is the control, changes it. A frequentist, a Boschloo and a Bayesian result on the same
`ExperimentInput` share one hash.

The data become one table of float64 values, written after a JSON header:

1. **Columns**, in a fixed order per entry point (table below). Numbers and booleans become
   float64, and values that are not numbers count as missing.
   - **Arm and test columns** hold an index instead of the label. Arms are numbered in the engine's
     arm order: the control first, then the others in sorted label order (only sorted order when
     there is no control). A test column of the interaction engine is numbered in sorted label
     order.
   - **SRM segment columns** hold each value's position in the sorted list of their distinct
     values (as strings), and that list goes in the header. Segment values are data, unlike
     variant labels.
2. **Rows.** Row-level data are sorted lexicographically, because no result depends on row order.
   Aggregated inputs keep their order (one row per arm), and so do trajectories (one row per
   challenger and look, in date order).
3. **Values.** Every NaN is written as the same NaN, and -0.0 as 0.0. Rows with missing values are
   kept: the hash describes the data as received.
4. **Bytes.** The header comes first, as UTF-8 JSON with sorted keys and no whitespace, e.g.
   `{"columns":[{"role":"arm"},{"role":"outcome"}],"format":1,"rows":1000,"sorted":true}`. Then one
   zero byte, then the table in row-major order as little-endian float64. The hash is the SHA-256
   of these bytes.

| Entry point | Columns (roles) |
|---|---|
| `ExperimentInput` (frequentist, Boschloo, Bayesian) | `visitors`, `conversions`; one row per arm |
| `run_lin_adjustment`, `run_ml_adjustment` | `arm`, `outcome`, `covariate`; with several covariates `covariate 1`, `covariate 2`, … in the order given |
| `run_comparison_suite` | `arm`, `outcome`; with `unit_col`, then `unit`: each unit id's position in the sorted list of distinct ids (as strings), the list itself excluded |
| `ContinuousMetricEngine.ratio_test_from_sums` | `units`, `sum_numerator`, `sum_denominator`, `sum_numerator_sq`, `sum_denominator_sq`, `sum_cross`; one row per arm, in the order given |
| `ContinuousMetricEngine.mean_test_from_sums` | `units`, `positive_units`, `negative_units`, `sum`, `sum_sq`, `sum_log`, `sum_log_sq`, `sum_log_cube`, `sum_log_fourth` (the last four NaN when not given); one row per arm, in the order given |
| `SRMEngine.calculate_chi_squared` | `observed`; one row per arm |
| `SRMEngine.diagnose_segments` | `arm`, then one `segment` per dimension present in the data |
| `InteractionEngine` (both methods) | one `test` per test column, `conversions`, `visitors` |
| `assess_risk` | `p_value`; one row |
| `check_units` | `unit` (the rank of its id among the sorted ids, NaN without one), `arm` (NaN outside `variants`), then one `blank_outcome` (0/1) per outcome column |
| `aa_check` | `unit` and `arm` as `check_units`, then one `metric` per metric, 0 for a missing value in `zero_if_missing` |
| `check_unit_counts` | `combination` (the sum of 2^j over its variants' indices j), `units`; one row per combination |
| `analyze()` | the method's: `ExperimentInput`'s columns for `fixed`, `exact` and `bayesian`; for `sequential` and `group_sequential`, `process_test_trajectory`'s, on the `looks` in the order given; with `values`, `mean_test_from_sums`'s for `fixed` and `bayesian`, and `process_mean_trajectory`'s on the `looks` for the sequential methods |
| `process_test_trajectory` (sequential and group-sequential) | `arm` (challenger index, in order of first appearance), `look` (index in date order), `visitors`, `conversions`, `control_visitors`, `control_conversions` (NaN in a one-sample test); one row per challenger and look, as the trajectory sees them (control counts filled forward). Dates are excluded. |

The format (`"format": 1`) changes only in a major release.

## Migrating from 2.x to 3.0 { #migrating-to-3 }

FOE 3.0 returns a model from every engine (roadmap item A4a). JSON written by 2.x keeps its keys,
so `foe.schemas.from_json` reads it unchanged; Python code that indexed results changes.

**Row results** (`run_lin_adjustment`, `SRMEngine.calculate_chi_squared`,
`SRMEngine.diagnose_segments`, `run_interaction_analysis`, `screen_pairwise_interactions`) return
models with the same field names as the 2.x dict keys. `analysis_settings` is an
`AnalysisSettings` model and `risk_flags` holds `RiskFlag` values (which compare equal to their
codes).

| 2.x | 3.0 |
|---|---|
| `row["p_value"]` | `row.p_value` |
| `row["analysis_settings"]["input_hash"]` | `row.analysis_settings.input_hash` |
| `json.dumps(rows)` | `foe.schemas.to_json(rows)` |
| `dict(row)` | `row.model_dump()` (`mode="json"` for plain strings) |

**Trajectories** (`SequentialEngine.process_test_trajectory`, `GSDEngine.process_test_trajectory`)
return one `SequentialTrajectory` or `GroupSequentialTrajectory` per challenger, with one look per
date, instead of one DataFrame. `trajectory.to_frame()` gives that challenger's looks as a
DataFrame, `trajectory.to_arrays()` as NumPy arrays, and `trajectory.final` the last look.

| 2.x column | 3.0 |
|---|---|
| `variant_name` | `trajectory.variant_name` (first column of `to_frame()`) |
| `visitors_var`, `conversions_var` (two-sample) | `visitors`, `conversions` |
| `visitors_ctrl`, `conversions_ctrl` | `control_visitors`, `control_conversions` (`None` in a one-sample test) |
| `info_fraction_t` | `information_fraction` |
| `marginal_z_bound` | `z_bound` |
| `max_visitors` (every row) | `trajectory.analysis_settings.max_visitors` |
| `status` (string) | `look.status` (`SequentialStatus` / `GroupSequentialStatus`; `to_frame()` gives strings) |

Input that 2.x answered with an empty DataFrame (an empty frame, no challenger, a two-sample frame
without the control, `max_visitors <= 0`) raises `ValueError`.
`VizEngine.get_sequential_chart_data` takes the list of trajectories.
