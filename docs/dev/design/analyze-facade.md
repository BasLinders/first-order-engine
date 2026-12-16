# One `analyze()` facade for experiments (roadmap item A4)

Status: **implemented 2026-12-16**; decisions in §9. A4a (the models, §3) shipped in 3.0.0; A4b (the
facade, §4) is for 3.4.0. Decisions 8–13 (2026-12-16) bring §4 and §5 in line with the engines as
they are after the C1 items.

## 1. Goal

A caller who wants to know whether a conversion experiment worked has to pick an engine, build its
input, run the SRM check separately, and merge four kinds of output: Pydantic models, dicts,
DataFrames and conclusion strings. A4 has two parts:

1. **One output form.** Every result FOE returns becomes a model with a JSON schema: the sequential
   and group-sequential DataFrames, and the five dict results that A3 typed as `TypedDict`s. This
   part is breaking (3.0.0).
2. **One entry point.** `analyze()` runs the SRM check and then the chosen method, and returns one
   `AnalysisResult` with the flags and settings of everything it ran. This part is additive.

A2 (recommendation), A6 (state across looks), B3 (metric roles and guardrails) and C1.2 (analysis
plan) build on `AnalysisResult`. A4 leaves room for them but adds none of their behaviour.

## 2. Today

- **Entry points.** `FrequentistEngine` (`run_synthesis`), `BoschlooEngine.run` and
  `BayesianEngine.run_probability_analysis` take an `ExperimentInput` and return lists of models.
  `SequentialEngine` and `GSDEngine.process_test_trajectory` take a DataFrame of cumulative counts
  and return a DataFrame. `SRMEngine.calculate_chi_squared` takes lists and returns a dict.
- **Sequential output.** One row per challenger and date, with the input columns (suffixed `_var`
  and `_ctrl` in the two-sample case) plus `llr`, `upper_bound`, `lower_bound`, `observed_diff`,
  `power`, `est_beta`, `max_visitors` and `status`. The group-sequential output has
  `info_fraction_t`, `z_score`, `alpha_spent`, `marginal_z_bound` and `status`. Neither has
  `risk_flags`, `schema_version` or `analysis_settings`, and an empty or control-less input returns
  an empty DataFrame instead of raising.
- **Dict output.** `run_lin_adjustment`, `calculate_chi_squared`, `diagnose_segments`,
  `run_interaction_analysis` and `screen_pairwise_interactions` return dicts or lists of dicts.
  They carry `risk_flags` and `analysis_settings` as keys (A1, A5).
- **Consumers in FOE.** `foe/viz/engine.py` (`get_sequential_chart_data`) reads the sequential
  DataFrame's `measurement_date`, `llr` and `status` columns.
- **Group-sequential status is anti-conservative.** `GSDEngine` labels a look `significant` when
  |z| exceeds the normal quantile of the *cumulative* alpha spent at that look. A proper boundary
  spends only the increment, given that no earlier look crossed. Under the null, with looks at
  equal information fractions and alpha = 0.05 two-sided (400,000 simulated paths, the engine's own
  spending functions):

  | Looks | O'Brien–Fleming-type | Pocock-type |
  |---|---|---|
  | 2 | 5.1% | 6.8% |
  | 4 | 5.9% | 9.0% |
  | 10 | 6.9% | 12.0% |

  This is an estimator defect, so A4 does not fix it (rule: no estimator changes without a
  derivation note). It is roadmap item C1.8, done and released before A4.

## 3. Output models (breaking)

### 3.1 Sequential and group-sequential trajectories

`process_test_trajectory` returns a list of models, one per challenger. Each holds the rows as a
list, one per look:

```text
SequentialTrajectory          GroupSequentialTrajectory
  schema_version                schema_version
  variant_name                  variant_name
  control_name (None: one-sample)  control_name
  baseline_cr (one-sample only)    baseline_cr
  looks: list[SequentialLook]   looks: list[GroupSequentialLook]
  final: SequentialLook         final: GroupSequentialLook   (the last look)
  risk_flags                    risk_flags
  analysis_settings             analysis_settings

SequentialLook                GroupSequentialLook
  measurement_date              measurement_date
  visitors, conversions         visitors, conversions
  control_visitors,             control_visitors,
  control_conversions (None:    control_conversions
    one-sample)                 information_fraction
  llr                           z_score
  upper_bound, lower_bound      alpha_spent
  observed_diff                 z_bound
  power, est_beta               status
  status
```

- `status` becomes a str-enum per engine (`winner`, `significant_loss`, `loser`, `continue`,
  `cap_reached`; and `significant`, `continue`, `cap_reached`), with the same values as today.
- Renamed, because the change is breaking anyway: `_var` / `_ctrl` columns become `visitors` /
  `control_visitors` and so on; `info_fraction_t` becomes `information_fraction`;
  `marginal_z_bound` becomes `z_bound`. `max_visitors` moves from every row to
  `analysis_settings`.
- `analysis_settings` echoes alpha, the per-comparison alpha after the Bonferroni correction the
  sequential boundary applies (`alpha / num_variants`), τ, β, `max_visitors`, the spending
  function (group-sequential), and an `input_hash` over the cumulative counts (rows sorted by date). This needs four new optional fields on
  `AnalysisSettings`: `tau`, `type_ii_error`, `max_visitors`, `spending_function`. The A5 note
  already reserved τ for this.
- Input errors raise `ValueError` instead of returning an empty result: an empty frame, a missing
  control in the two-sample case, `max_visitors <= 0`.
- Each trajectory has `to_arrays() -> dict[str, np.ndarray]` (one array per look field) and
  `to_frame() -> pd.DataFrame` (one row per look, today's row layout with the new names), so that
  callers and `foe.viz` can migrate with one call.

### 3.2 Dict results

The five `TypedDict`s in `foe/core/models/dict_results.py` become `FoeModel`s with the same field
names: `LinAdjustmentRow`, `SrmCheck`, `SrmSegmentRow`, `InteractionTerm` and
`InteractionScreenTerm`. Each gains `schema_version`. `analysis_settings` becomes the
`AnalysisSettings` model, as on the other results. Callers change `row["p_value"]` to
`row.p_value`; `foe.schemas.to_json` / `from_json` work as for the other models. The A3 workaround
for `TypedDict` serialization (`pydantic_core.to_json` with `inf_nan_mode`) is then no longer
needed for results.

### 3.3 What stays

`ExperimentInput`, `FrequentistResult`, `BoschlooResult`, `BayesianResult`,
`ContinuousMetricResult` and `DecisionRiskResult` keep their fields. Forecasting and pretest outputs
are out of scope (not experiment results; as in A1).

## 4. `analyze()` (additive)

```python
from foe import analyze          # also foe.analysis.analyze

result = analyze(
    variants=["control", "b", "c"],       # control first
    visitors=[10_000, 10_050, 9_980],
    conversions=[500, 560, 512],
    method="fixed",                       # fixed | exact | bayesian | sequential | group_sequential
    expected_split=None,                  # None: equal
    alpha=None,                           # None: 0.05; the Bayesian method takes none
    look_id=None,
    looks=None,                           # cumulative counts per date, required for the
                                          # sequential methods
    options=None,                         # method options (below)
)
```

- **Input.** One conversion metric, as counts. The sequential methods also take `looks`: a list of
  `SequentialDataPoint` (already a model), and the counts must equal the last look's. `options` is
  one model per method:

  | Method | Options | Fields (default) |
  |---|---|---|
  | `fixed` | `FixedOptions` | `alternative` (two-sided), `reduction_factor` (1.0) |
  | `exact` | `ExactOptions` | `alternative` (two-sided), `max_visitors_per_arm` (1,000), `sampling_points` (32) |
  | `bayesian` | `BayesianOptions` | `beta_prior` (Beta(1, 1)), `lift_prior` (N(0, 1) on log lift), `history` (none), `n_samples` (100,000), `seed` (drawn) |
  | `sequential` | `SequentialOptions` | `tau` (required), `type_ii_error` (0.2), `max_visitors` (no cap) |
  | `group_sequential` | `GroupSequentialOptions` | `max_visitors` (required), `spending_function` (O'Brien–Fleming-type), `alternative` (two-sided) |

  `options=None` takes the defaults; the two sequential methods have a required field, so they
  need options. Options of another method raise. `alpha` becomes the `ExperimentInput`'s
  `confidence_level = 1 - alpha` (decision 8). The sequential methods compare every challenger with
  the control, `variants[0]` (decision 12).
- **Steps.**
  1. Build and validate an `ExperimentInput`.
  2. SRM: `calculate_chi_squared` on the visitor counts against `expected_split`, at FOE's SRM
     alpha (0.01, as today; echoed as the new optional `AnalysisSettings.srm_alpha`). A mismatch adds the gating flag `srm_detected` and the analysis still
     runs (decision 4).
  3. The method: `run_synthesis`, Boschloo, the Bayesian engine, or the trajectory of one of the
     sequential engines.
- **Output.**

  ```text
  AnalysisResult
    schema_version
    method                     the method run
    arms: list[ArmSummary]     label, visitors, conversions, rate; control first
    srm: SrmCheck
    comparisons: list[...]     one per challenger: FrequentistResult | BoschlooResult |
                               BayesianResult | SequentialTrajectory |
                               GroupSequentialTrajectory, as `method` says
    guardrails: list[...]      always [] until B3
    secondary: list[...]       always [] until B3
    recommendation: None       always None until A2
    risk_flags                 the union of every part's flags, in enum order
    analysis_settings          the method's settings (input_hash and look_id as the
                               engine set them), plus srm_alpha and expected_ratio
                               (expected_split, equal weights when None)
  ```

  `AnalysisResult.to_arrays()` returns one NumPy array per numeric comparison field, one entry per
  challenger in arm order (for trajectories, the final look). An interval field becomes two arrays,
  `<name>_lower` and `<name>_upper`; a missing value is NaN. With `to_json` / `from_json` that
  meets the JSON + NumPy rule.
- **`input_hash`.** For `fixed`, `exact` and `bayesian` it is the hash of the arm counts, as on
  the engines' results. For the sequential methods it is the engine's trajectory hash, which covers
  every look; the arm counts are the last look's, so it covers them too (decision 13).
- **What the facade does not do.** It invents no new statistics: every number comes from an engine
  that exists today, unchanged. It runs one method per call (C1.1 adds sensitivity methods). It
  writes no files and keeps no state (A6 adds state).

`bayesian_arms` in the roadmap's field list becomes the method-neutral `arms`. Per-arm posterior
summaries are already in each `BayesianResult`.

## 5. Where the code goes

- `foe/analysis/` (new): `facade.py` (`analyze`). The options and `AnalysisResult` /
  `ArmSummary` are models in `foe/core/models/analysis.py`, exported from `foe.core.models`, so
  `foe.schemas` publishes their JSON schemas with the other inputs and outputs; `foe.analysis`
  re-exports them.
- `foe/sequential/engine.py` and `gsd_engine.py` build models instead of DataFrames; the vectorized
  NumPy code stays.
- `foe/viz/engine.py` takes a `SequentialTrajectory` (or a list of them).
- `foe.analyze` re-exported from `foe/__init__.py` (new; today `foe` has no top-level module and
  is a namespace package). The new module loads `analyze` on first use (a module-level
  `__getattr__`), so `import foe` alone imports no engine, NumPy, SciPy or pandas (decision 11).
- All modules stay under the 600-line limit; the facade imports engines through their packages.

## 6. Versions and pull requests

- **2.3.0 (released) and 2.4.0 first:** 2.3.0 carries A5. C1.8 fixes the group-sequential
  boundary as 2.4.0, so the last 2.x has a correct method and A4a converts a correct engine.
- **A4a, breaking (3.0.0):** §3, trajectory and dict results become models, with `to_frame()` for
  migration. `changes/*.breaking.md` with a migration table (old key or column → new field).
- **Python 3.10 dropped in 3.0.0** (agreed 2026-12-13; done on branch `build/drop-python-3.10`,
  announced in 2.4.0), in its own PR before A4a and released with it:
  - `requires-python = ">=3.11"`; the unit-test matrix becomes 3.11–3.14; the format, lint and
    pull-request jobs move from 3.10 to 3.11.
  - Python 3.10 reached end of life in October 2026, and numpy 2.3, scipy 1.16 and pandas 3.0
    need 3.11 or later, so on 3.10 FOE is only tested against older versions.
  - The 3.10 job is what installs scipy 1.15.3 today, the version the downstream consumer pins
    (with numpy 2.3.1 and pandas 2.3.0). It is replaced by a job on 3.11 with exactly those pins,
    so the consumer's stack stays tested on purpose instead of by accident.
  - `docs/stability.md` gains a rule: a Python version is dropped only in a major release, and
    only after its end of life.
  - A `breaking` fragment.
- **A4b, additive (3.x):** §4, the facade.

Two PRs keep each reviewable; A4b depends on A4a for its `comparisons` types.

## 7. Compatibility

- Breaking for every caller of the trajectory and dict results; nothing else changes. The schema
  snapshot changes for those models; `schema_version` stays `"1"` for the unchanged models.
  Decision 5 kept `"1"` for all of them (settled 2026-12-13).
- `docs/stability.md` gets a 2.x → 3.0 migration section; the downstream consumer pins FOE and
  updates on its own schedule.
- No numbers change: the trajectory values are the DataFrame values, renamed.
- Python 3.10 is no longer supported from 3.0.0 (§6).

## 8. Tests

- Trajectories: for fixed inputs, every look field equals today's DataFrame column (fixtures built
  from the current output before the change); `to_frame()` round-trips; errors raise; JSON and
  schema round trips.
- Dict results: the existing tests move from `row["x"]` to `row.x`; values unchanged.
- Facade: each method's comparisons equal a direct engine call on the same input; SRM always runs;
  `srm_detected` reaches the top-level flags; `risk_flags` is the deduplicated union; options for
  the wrong method raise; `looks` that disagree with the counts raise; `to_arrays()` shapes;
  `input_hash` equals the engine-level hash.
- Schema snapshot regenerated; public API test lists `analyze` and the new models.

No estimator changes, so no derivation note, oracle or calibration entry applies.

## 9. Decisions

1. **Split.** C1.8 as 2.4.0, then A4a (models, breaking,
   3.0.0) and A4b (facade, additive) as two PRs (§6). Alternative: one PR and one release for
   A4a and A4b.
2. **Trajectory shape.** One model per challenger with a list of look rows, plus
   `to_arrays()` and `to_frame()` (§3.1). Alternative: columnar models (one list per field), closer
   to NumPy but harder to read and to validate per look.
3. **Renames while breaking.** Rename the `_var` / `_ctrl`, `info_fraction_t` and
   `marginal_z_bound` columns now (§3.1), since the change breaks callers anyway. Alternative: keep
   today's names as field names.
4. **SRM in the facade.** Always run it; a mismatch adds `srm_detected` and the
   analysis still runs, so the caller sees both (A2 then turns the gating flag into
   `investigate_data_quality`). Alternative: stop after a mismatch and return no comparisons.
5. **Schema version for changed models.** Stays `"1"`. No JSON shape A4a touches breaks: the row
   results keep their keys and the trajectories had no schema before, and `docs/stability.md`
   moves the version only when an output schema breaks. Alternative: move it to `"2"` with 3.0.0,
   since A3 defined it as one version for all results.
6. **Group-sequential in the facade.** C1.8 is done before A4, so the facade offers
   `group_sequential` from the start, with the corrected boundary. The A4a trajectory model takes
   C1.8's fields.
7. **Guardrails and secondary metrics.** The roadmap puts them in A4. The fields exist but stay
   empty until B3, which defines metric roles, corrections across metrics and the
   guardrail outcome. A guardrail run now as a plain two-sided test would invite reading "not
   significant" as "safe". Alternative: run secondary conversion metrics now with the primary
   method and no correction across metrics.
8. **`alpha` in the facade.** `analyze()` takes `alpha` (default 0.05), as the A4 signature has
   it, and passes `confidence_level = 1 - alpha` to `ExperimentInput`, which the fixed and exact
   engines read. `alternative` is a method option (fixed, exact, group-sequential), because
   the mixture sequential test and the Bayesian method have no direction. Alternative:
   `confidence_level` as the facade argument, as on `ExperimentInput`.
9. **`alpha` and the Bayesian method.** The Bayesian method has no significance level, so
   `alpha=None` is the default and an `alpha` given with `method="bayesian"` raises. Alternative:
   ignore it, which lets a caller believe a level was applied.
10. **Options models.** `BayesianOptions` carries the C1.15 priors: `beta_prior`, `lift_prior`
    (default N(0, 1) on log lift, as on the engine), `history`, `n_samples` and `seed`, as the
    pydantic settings models (`BetaPriorSettings`, `LiftPriorSettings`, `HistorySettings`, the
    same fields as the engine's `BetaPrior`, `LiftPrior` and `History`, which it also accepts).
    `ExactOptions` is added for Boschloo's `max_visitors_per_arm` and `sampling_points`.
    `SequentialOptions.tau` and `GroupSequentialOptions.max_visitors` have no default: the
    mixing variance comes from the MDE (`tau = MDE²`) and the horizon from the plan, and no
    value is right for every test. Alternative: the defaults of `SequentialConfig` (`tau` 0.01,
    an absolute MDE of 10 points, and `max_visitors` 10,000).
11. **`foe/__init__.py`.** `from foe import analyze` needs a package module, which turns `foe` from
    a namespace package into a regular one. It loads `analyze` lazily, so `import foe` stays
    cheap, and exports only `analyze`. Alternative: `from foe.analysis import analyze` only, with
    no top-level module.
12. **Looks.** `looks` is a list of `SequentialDataPoint`; its `date` becomes the engines'
    `measurement_date`. Every variant needs looks, no other variant may have any, and each arm's
    latest look must equal its `visitors` and `conversions`. The sequential methods are always
    two-sample, against `variants[0]`; the one-sample tests stay on the engines. The facade
    counts the challengers for the mixture test's Bonferroni boundary. Alternative: take the
    counts from the last look and drop `visitors` and `conversions` for these methods.
13. **`input_hash` of the sequential methods.** The top-level `analysis_settings` is the
    engine's, with `srm_alpha` and `expected_ratio` added, so its `input_hash` is the trajectory
    hash over every look, the hash a direct engine call gives. Alternative: the hash of the arm
    counts for every method, which would not change when an earlier look does.
