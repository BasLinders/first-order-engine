# Stability and JSON

What FOE promises between releases, and how its results are written as JSON.

## What is public

- **Package-level names**: what each package exports in its `__all__` (see the
  [API reference](reference/index.md)). Modules inside a package are an implementation detail.
- **Result fields and dict keys**: the fields of every result model, and the keys of every dict
  result (described by `LinAdjustmentRow`, `SrmCheck`, `SrmSegmentRow`, `InteractionTerm` and
  `InteractionScreenTerm` in `foe.core.models`).
- **Risk-flag codes** and their severities ([Risk flags](risk-flags.md)).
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

- **Text meant for people**: `conclusion`, `warning`, `warnings`, `fit_warnings` and the like can
  be reworded in a minor release. Programs should read the fields and `risk_flags`, not the text.
- **Numbers after a method fix**: when a statistical method is corrected, results change in the
  release that fixes it. The changelog says what changed and why.

## Supported Python versions

FOE supports the Python versions that are still maintained upstream, from 3.11 on, and CI tests
each of them. A Python version is dropped only in a major release, only after it has reached its
end of life, and the release before announces it.

## `schema_version`

Every top-level result carries `schema_version`, currently `"1"`: `FrequentistResult`,
`BoschlooResult`, `BayesianResult`, `ContinuousMetricResult`, `DecisionRiskResult`,
`ForecastingResult`, and each dict result. It is one version for the whole result contract. It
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
- **Dict results and lists**: use `foe.schemas.to_json(value)`, not `json.dumps`, which would
  write bare `Infinity` and `NaN` (not valid JSON). `foe.schemas.from_json(name, text)` validates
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

Every experiment result carries `analysis_settings` (`foe.core.models.AnalysisSettings`). Model
results have it as a field, and dict results as a `"analysis_settings"` key holding the same object
as a plain dict. It records how the result was computed:

- **Settings as used:** defaults are filled in and alpha is given both before and after correction
  (`alpha`, `alpha_per_comparison`, `correction`), along with the alternative, φ, the priors,
  `n_samples`, the continuous engine's routing thresholds and the SRM `expected_ratio`. A field is
  `null` when the method does not use that setting. Fields for later methods (τ, folds, ROPE,
  margin, estimand, plan hash) are added, as optional fields, when those methods arrive.
- **`seed`** (Bayesian): pass it back as `run_probability_analysis(..., seed=...)` to reproduce the
  result exactly, on any engine.
- **`look_id`:** your identifier for this look at the data, echoed unchanged. Set it on
  `ExperimentInput`, or pass it to `run_lin_adjustment` and `run_comparison_suite`. A
  fixed-horizon result with a `look_id` gets the `fixed_horizon_peeking` flag.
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
   Aggregated inputs keep their order (one row per arm).
3. **Values.** Every NaN is written as the same NaN, and -0.0 as 0.0. Rows with missing values are
   kept: the hash describes the data as received.
4. **Bytes.** The header comes first, as UTF-8 JSON with sorted keys and no whitespace, e.g.
   `{"columns":[{"role":"arm"},{"role":"outcome"}],"format":1,"rows":1000,"sorted":true}`. Then one
   zero byte, then the table in row-major order as little-endian float64. The hash is the SHA-256
   of these bytes.

| Entry point | Columns (roles) |
|---|---|
| `ExperimentInput` (frequentist, Boschloo, Bayesian) | `visitors`, `conversions`; one row per arm |
| `run_lin_adjustment` | `arm`, `outcome`, `covariate` |
| `run_comparison_suite` | `arm`, `outcome` |
| `SRMEngine.calculate_chi_squared` | `observed`; one row per arm |
| `SRMEngine.diagnose_segments` | `arm`, then one `segment` per dimension present in the data |
| `InteractionEngine` (both methods) | one `test` per test column, `conversions`, `visitors` |
| `assess_risk` | `p_value`; one row |

The format (`"format": 1`) changes only in a major release.
