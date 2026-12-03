# Handoff: split oversized FOE modules into packages

Context for a fresh Claude Code session. Repo: `BasLinders/first-order-engine` (FOE). Only consumer that matters: `BasLinders/hexkit` (public; Streamlit app). Read the "Verified facts" before changing anything; re-verify them if FOE `main` has moved since 2026-12-03.

## Goal

Several files have grown too large. Split them into packages of focused modules **without changing behavior or the public API**. Pure moves only: the test suite and `r_validation/` must pass unchanged — that is the proof.

## Targets (line counts as of 2026-12-03)

| File | Lines | Split into |
|---|---|---|
| `foe/core/models.py` | 1206 | `foe/core/models/` package: `common.py` (AlternativeHypothesis, ExperimentInput, BusinessCaseInput), `frequentist.py`, `bayesian.py`, `continuous.py`, `sequential.py`, `forecasting.py`, `extraction.py` (BQConnectionConfig … TimeSeriesExtractionParams, ~490 lines) |
| `foe/data/sql/experiments.py` | 1637 | `foe/data/sql/experiments/` package, one module per existing section header: `baseline`, `binomial`, `continuous`, `shared_scan`, `sequential`, `interaction`, `autodetect` |
| `foe/continuous/operations.py` | 1229 | `_types.py` (NegBinFitResult, _PathOutcome, _finite_or_none, NB_ALPHA_LOWER_BOUND), `outliers.py`, `posthoc.py` (welch_anova, eta_squared, _pairs, tukey_hsd, games_howell, dunn_test), `gamma.py`, `negbin.py`, `paths.py` (`_run_*_path`), `monetary.py`, `engine.py` (class, conclusion text, run_comparison_suite) |
| `foe/frequentist/operations.py` | 1000 | `conclusions.py`, `adjustment.py` (apply_cuped, run_lin_adjustment, calculate_aggregate_variance_factor), `power.py` (_alternative_rate, analytical + bootstrap power), `monetary.py`, engine module (run_ztest, run_synthesis, apply_sidak, thin risk wrappers). Existing `risk.py`, `confidence.py`, `boschloo.py` stay as-is. |
| `foe/pretest/operations.py` | 799 | `_math.py` (private helpers), `mde.py`, `sample_size.py`, `power.py`, `conclusions.py`. Existing `pretest/forecasting.py` stays. Optional / lowest priority. |

Leave alone: bayesian, sequential, forecasting, viz, behavioral, interaction, srm, `data/engine.py` (all < ~650 lines and cohesive).

Each file already has `# ---- #` section headers marking these seams.

## Approach (decided)

1. **Facade class stays.** The engine class keeps every method name; bodies move to module-level functions, e.g. `tukey_hsd = staticmethod(_posthoc.tukey_hsd)`. Most methods are already `@staticmethod` (17 in continuous, 12 in frequentist).
2. **Package-level imports become canonical**: each `__init__.py` re-exports the public names (`from foe.continuous import ContinuousMetricEngine`). This decouples hexkit from file layout.
3. **`operations.py` stays as a re-export shim** (emitting `DeprecationWarning`) for one release, then is removed. For `core/models` and `data/sql/experiments`, the package `__init__` itself preserves the old import path, so no shim and no warning are needed.
4. **One PR per target**, in this order: `core/models` → `data/sql/experiments` → `continuous` → `frequentist` → `pretest`. Inside each PR, keep the move as its own commit so `git blame -C` keeps history.
5. Release as **1.2.0** with shims; remove shims in the following release after hexkit migrates.

## Hexkit's FOE surface (verified 2026-12-03, hexkit default branch)

Everything below must keep working via the old import paths.

- **Pin:** hexkit `requirements.txt` has `foe[bigquery] @ git+https://github.com/BasLinders/first-order-engine.git@cf10d3d9ee648602a88bcf6332f9103f1854277a` — this predates the native-stats PRs #26–#34. **Recommendation: bump the pin to current FOE `main` and validate hexkit first, as a separate step, before the split lands**, so statistical changes and structural changes aren't mixed.
- `foe.continuous.operations.ContinuousMetricEngine`: `detect_outliers`, `winsorize_series`, `fit_gamma`, `fit_negbin` (hexkit reads `NegBinFitResult.params[0]`), `is_count_kpi`, `run_comparison_suite`, `run_business_case`, `generate_monetary_conclusion`.
- `foe.frequentist.operations`: `FrequentistEngine`, `apply_sidak`; methods `run_synthesis`, `calculate_aggregate_variance_factor`, `estimate_monetary_impact_per_variant`, `generate_monetary_conclusion`.
- `foe.frequentist.risk` imported as a module (`foe_risk`): `assess_risk`, `resolve_prior`, `fpr_at_p_value`, `false_positive_risk`, `false_negative_discovery_rate`, `PRIOR_PRESETS`, `DEFAULT_PRIOR`, `DEFAULT_SENSITIVITY_MODE`. Not being split.
- `foe.pretest.operations.PretestEngine`: `calculate_mde_table`, `calculate_mde_table_continuous`, `calculate_fixed_sample_size`, `calculate_fixed_sample_size_continuous`, `calculate_power_binomial`, `calculate_power_continuous`, `compound_per_visitor_moments`, `get_z_alpha`, `calculate_mde_from_forecast`, and the **private `_relative_mde`** — keep it on the class; ideally add public `relative_mde` and keep `_relative_mde` as an alias until hexkit switches.
- `foe.pretest.forecasting.TrafficForecastingEngine`.
- `foe.data.sql.experiments` imported as a module (`_foe_experiments`): `build_baseline`, `build_binomial`, `build_continuous`, `build_sequential`, `build_interaction`, `build_shared_scan_select`, `build_binomial_from_shared_scan`, `build_continuous_from_shared_scan`, `build_autodetect_variants_query`, `build_autodetect_event_names_query`, `build_autodetect_kpi_query`. The new package `__init__` must re-export all of these.
- `foe.data.DataEngine`.
- `foe.core.models`: AlternativeHypothesis, AnalysisUnit, VarianceScaling, BQConnectionConfig, BaselineExtractionParams, BinomialExtractionParams, BusinessCaseInput, ContinuousApproach, ContinuousExtractionParams, ContinuousMetricConfig, DateRange, ExperimentDefinition, ExperimentInput, InteractionExtractionParams, SequentialExtractionParams.
- Not split, but used: `foe.bayesian.operations` (BayesianEngine, LiftPrior, get_lift_prior, mc_margin, prior_prob_positive_lift), `foe.sequential.operations` (SequentialEngine, TestType), `foe.srm.operations.SRMEngine`, `foe.interaction.operations.InteractionEngine`, `foe.behavioral.operations.BehavioralEngine`, `foe.frequentist.boschloo.BoschlooEngine`, `foe.frequentist.confidence.compute_non_inferiority`.
- Hexkit does not subclass any FOE engine.

To re-verify: `grep -rhoE "from foe[a-zA-Z_.]* import [^#]+|import foe[a-zA-Z_.]*" --include=*.py .` in a hexkit clone.

## Gotchas

- **`tests/test_dependency_boundary.py`**: `ALLOWED_ELSEWHERE` is keyed by file path (e.g. `"continuous/operations.py": {"scipy.stats"}`) and fails on stale entries. When scipy.stats imports move into new files, update the keys in the same PR.
- **Internal `self.` dispatch**: e.g. `_run_gamma_path` calls `self.fit_unit_model`, `_run_heuristic_path` calls `self.tukey_hsd` etc. As free functions these become direct calls. Safe because nothing subclasses the engines, but keep it in mind.
- **Opportunity (optional, aligns with `docs/dependency-reduction.md`)**: welch_anova, eta_squared, tukey_hsd, games_howell, dunn_test are pure statistics and arguably belong in `foe/stats/oneway.py`. Doing this during the continuous split shrinks dependency-reduction steps 6 and 8. If done, it is no longer a pure move — keep it in a separate commit.
- **Possible duplication**: `estimate_monetary_impact_per_variant` / `generate_monetary_conclusion` exist in both continuous and frequentist. Check whether a shared helper makes sense — later, not during the move.
- `build_binomial` (~330 lines) and `build_binomial_from_shared_scan` (~280) are huge single functions; splitting the file doesn't fix that. Out of scope.
- Update the **README repository-structure tree** in each PR.
- Check `r_validation/*.ipynb` and `tests/` imports still resolve (they will if re-exports are complete).
- `pyproject.toml` coverage `omit` uses per-package globs (`foe/pretest/*` etc.) — still correct after the split.
- `foe/*/__init__.py` files are currently empty (except `foe.data`, `foe.data.sql`, `foe.stats`).

## Open question for the user

- Does `BasLinders/first-order-pipeline` (named in FOE's README as a consumer, installs from `@main`) still import FOE? If yes, it also needs the import migration, or it relies on shims longer.

## Verification per PR

```bash
pytest -q                       # must pass with zero test edits (except ALLOWED_ELSEWHERE keys)
flake8 foe
python -c "from foe.continuous.operations import ContinuousMetricEngine as E; print(E.fit_negbin, E.tukey_hsd)"
# hexkit smoke test: in a hexkit clone, install this branch and import every page module
pip install -e /path/to/first-order-engine && python -c "import ast,sys; ..."  # or run the Streamlit pages' imports
```

## Git

Work on a feature branch per PR, open as draft PR. Commit the pure move separately from any follow-up cleanup.
