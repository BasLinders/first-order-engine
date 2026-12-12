# Stability and JSON

What FOE promises between releases, and how its results are written as JSON.

## What is public

- **Package-level names**: what each package exports in its `__all__` (see the
  [API reference](reference/index.md)). Modules inside a package are an implementation detail.
- **Result fields and dict keys**: the fields of every result model, and the keys of every dict
  result (described by `LinAdjustmentRow`, `SrmCheck`, `SrmSegmentRow`, `InteractionTerm` and
  `InteractionScreenTerm` in `foe.core.models`).
- **Risk-flag codes** and their severities ([Risk flags](risk-flags.md)).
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
