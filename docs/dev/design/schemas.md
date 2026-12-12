# Schemas, versioning and JSON encoding (roadmap item A3)

Status: **implemented.** The maintainer signed off on 2026-12-12 with the recommendation for each
decision in §8. The user-facing page is [Stability and JSON](../../stability.md). Two details
settled during implementation: Pydantic 2.8 is the oldest version checked (2.7 could not be
installed for testing), so it is the new floor; and the snapshot test compares the schemas as a
contract (names, required fields, types, enums), ignoring titles, descriptions and
`additionalProperties: true`, because Pydantic versions differ in those details.

## 1. Goal

A caller in a cloud environment receives FOE's results as JSON and needs three things that FOE does
not give today:

1. **A published schema** for every input and output, so a service can validate payloads and
   generate client types without importing FOE.
2. **A version on every result**, so a stored or queued result says which contract it follows.
3. **JSON that round-trips.** Today an infinite interval bound serializes as `null`, and that JSON
   does not validate back into the model (one-sided `ci_diff`; unbounded `ci_relative`, since
   C1.5). Dict results are worse: `json.dumps` writes `Infinity` and `NaN`, which are not JSON at
   all, and strict parsers reject them.

Rule 9 asks for JSON that round-trips with an explicit encoding for infinite and missing values;
rule 10 asks that field names and flag codes change only in a major version. A3 makes both
checkable.

## 2. Today

- 34 Pydantic models in `foe.core.models`, all `frozen=True`, no shared base class. Pydantic's
  default writes `inf`, `-inf` and `nan` as `null`.
- Non-finite values reach models in `ci_diff` and `ci_relative` (one-sided or unbounded intervals).
  `ContinuousMetricResult` already maps non-finite statistics to `None`.
- Five results are plain dicts: `run_lin_adjustment` (nan when a variant is fit exactly),
  `SRMEngine.calculate_chi_squared`, `SRMEngine.diagnose_segments`,
  `InteractionEngine.run_interaction_analysis` and `screen_pairwise_interactions` (nan for terms
  that cannot be estimated).
- Two public inputs are dataclasses, not models: `BetaPrior` and `LiftPrior` (`foe.bayesian`).
- No schema is published, and no result carries a version.

## 3. JSON encoding of non-finite values

Every FOE model writes non-finite floats as strings: `"Infinity"`, `"-Infinity"` and `"NaN"`.
Pydantic supports this as a model setting (`ser_json_inf_nan="strings"`), and reads the same strings
back, so `model_validate_json(model_dump_json())` returns an equal model. Checked on Pydantic 2.13
for a tuple bound, a plain float field, a list of models, and JSON written without the new
`schema_version` field (§6).

- **Meaning.** `"Infinity"` / `"-Infinity"`: a bound that does not exist (a one-sided or unbounded
  interval). `"NaN"`: a value FOE computed but that is undefined (e.g. the standard error of a term
  the data cannot estimate). `null`: not computed or not applicable (an `Optional` field), as today.
- **Schema.** Pydantic still describes such fields as `"type": "number"`, which the strings would
  then violate. A schema generator subclass in `foe.schemas` describes every float as a number or
  one of the three strings, so the published schema matches the payloads.
- **Where.** One shared base class, `FoeModel` (`frozen=True`, the encoding setting), for every
  model in `foe.core.models`. This is internal: no field or name changes.
- **NumPy form.** Unchanged: arrays keep `np.inf` and `np.nan`.

Alternatives (§8, question 1): keep `null` and document that a null bound means unbounded (no
change for readers, but `null` would then mean two things, and the round trip would still need a
custom validator); or write the bare constants `Infinity` / `NaN` (round-trips in Python, but it is
not JSON and strict parsers reject it).

## 4. Schemas

A new public module, `foe.schemas`:

- `all_schemas() -> dict[str, dict]`: the JSON schema of every public input and output, keyed by
  name: the 34 models, the two prior dataclasses, and the five dict results (§5). Built with
  Pydantic's own generator and the subclass from §3, in validation mode: the schema of what FOE
  accepts, which includes everything it writes.
- `schema(name) -> dict` for one entry.
- **Committed snapshot.** `tools/export_schemas.py` writes each schema to
  `docs/schemas/<Name>.json`. These are served with the docs, so a service can fetch them by URL.
  A test fails when the snapshot differs from what the code generates, so every contract change
  shows up in the diff of the PR that makes it.

State and plan models (A6, B-items) join `all_schemas()` when they are added; the snapshot test
makes that automatic.

## 5. Dict results

The five dict results stay dicts in A3: turning them into models would break every caller that
indexes them (`r["p_value"]`), and A4 replaces them with models inside `AnalysisResult` anyway.
For A3 each gets a `TypedDict` describing its keys and types (`LinAdjustmentRow`, `SrmCheck`,
`SrmSegmentRow`, `InteractionTerm`, `InteractionScreenTerm`). These are documentation and schemas
only; the functions return the same dicts.

- `foe.schemas.to_json(value) -> str` serializes a model, a dict result or a list of either with the
  §3 encoding, so a caller never needs `json.dumps` on FOE output. It uses Pydantic's core
  serializer in its strings mode, which applies to models, dicts and lists alike. (A `TypedDict`'s
  own config does not apply the encoding on Pydantic 2.13, so the helper does not rely on it.)
- `foe.schemas.from_json(name, text)` validates JSON back into the model or dict.

## 6. Versioning

- `schema_version: Literal["1"] = "1"` on every top-level result: `FrequentistResult`,
  `BoschlooResult`, `BayesianResult`, `ContinuousMetricResult`, `DecisionRiskResult`,
  `ForecastingResult`, and a `"schema_version"` key on the five dict results. Not on nested parts
  (`PairwiseComparisonResult`, `TwoPartResult`, `ForecastPoint` and the like) or inputs.
- One version for the whole contract, not one per model: a reader checks one number.
- It changes only with a breaking change to an output schema (a field removed, renamed or retyped,
  a meaning changed), and only in a major FOE release. Additive changes (a new optional field, a new
  flag code) keep it.
- JSON written before A3 has no `schema_version`; it validates as `"1"`.

## 7. `docs/stability.md`

A user-facing page with the promises, in one place:

- what is public (package-level names, result fields, dict keys, flag codes, schemas);
- what a major, minor and patch release may change;
- `schema_version` and the JSON encoding of §3;
- what is not covered: conclusion and warning texts (for people, may be reworded in a minor
  release), and the numeric results themselves when a method is corrected (announced in the
  changelog).

## 8. Decisions for the maintainer

1. **Encoding of non-finite values.** Recommended: strings (`"Infinity"`, `"-Infinity"`, `"NaN"`),
   valid JSON that round-trips. Alternatives in §3.
2. **Dict results.** Recommended: keep them as dicts, add `TypedDict` schemas and `to_json` /
   `from_json`; models come with A4. Alternative: convert them to models now, a breaking change.
3. **One contract version.** Recommended: a single `schema_version` for all results. Alternative:
   a version per model, finer but more for readers to track.
4. **Where schemas live.** Recommended: generated by `foe.schemas`, with a committed snapshot in
   `docs/schemas/` that a test keeps in step and the docs site serves.
5. **Scope of "every input".** Recommended: every public model, including the BigQuery extraction
   parameters and the two prior dataclasses. `NegBinFitResult` (a dataclass of NumPy arrays) is
   left out: it is a numeric helper output, not a JSON result.

## 9. Compatibility

- **JSON readers:** a non-finite value changes from `null` to a string. That is a visible change for
  a reader of one-sided `ci_diff` or unbounded `ci_relative`. It fixes a round trip that fails
  today, but it should be listed in the changelog as a change to output, not only as an addition.
- **Python callers:** unchanged. Fields, values and dict keys stay; results gain `schema_version`.
- Callers that compare a dict result's full key set see the new `"schema_version"` key, as with
  `risk_flags`.
