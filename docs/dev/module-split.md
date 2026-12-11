# Split oversized FOE modules into packages

> **Status: completed (2026-12-04), released as FOE 2.0.0.** All targets are split, every
> `operations.py` is gone, and the consumer app has migrated to the package-level imports. This
> document is kept as a record of the decisions; do not act on it. New splits follow the
> rule in `tests/test_module_size.py`.

Context for this operation. Repo: `BasLinders/first-order-engine` (FOE). Only consumer that matters: a downstream Streamlit app ("the consumer app" below). Read the "Verified facts" before changing anything; re-verify them if FOE `main` has moved since 2026-12-03.

## Goal

Several files have grown too large. Split them into packages of focused modules **without changing behavior**, and in the same pass give every FOE subpackage a clean, package-level public API. Import paths change (no shims, no deprecation period); behavior does not. The test suite and `r_validation/` must pass with only import-line edits — that is the proof.

Breaking import paths is acceptable because the consumer app pins FOE to an exact commit SHA: nothing here reaches it until its pin is bumped, and its imports are migrated in that same change (see "Consumer migration").

## Targets (line counts as of 2026-12-03)

| File | Lines | Split into |
|---|---|---|
| `foe/core/models.py` | 1206 | `foe/core/models/` package: `common.py` (AlternativeHypothesis, ExperimentInput, BusinessCaseInput), `frequentist.py`, `bayesian.py`, `continuous.py`, `sequential.py`, `forecasting.py`, `extraction.py` (connection, filters, KPIs, experiment extraction params), `event_log.py`, `timeseries.py`. Done in PR 1; the file had grown to 1427 lines, so the extraction section was split three ways to mirror `foe/data/sql/`. |
| `foe/data/sql/experiments.py` | 1637 | `foe/data/sql/experiments/` package, one module per existing section header: `baseline`, `binomial`, `continuous`, `shared_scan`, `sequential`, `interaction`, `autodetect` |
| `foe/continuous/operations.py` | 1229 | `_types.py` (NegBinFitResult, _PathOutcome, _finite_or_none, NB_ALPHA_LOWER_BOUND), `outliers.py`, `posthoc.py` (welch_anova, eta_squared, _pairs, tukey_hsd, games_howell, dunn_test), `gamma.py`, `negbin.py`, `paths.py` (`_run_*_path`), `monetary.py`, `engine.py` (class, conclusion text, run_comparison_suite) |
| `foe/frequentist/operations.py` | 1000 | `conclusions.py`, `adjustment.py` (apply_cuped, run_lin_adjustment, calculate_aggregate_variance_factor), `power.py` (_alternative_rate, analytical + bootstrap power), `monetary.py`, engine module (run_ztest, run_synthesis, apply_sidak, thin risk wrappers). Existing `risk.py`, `confidence.py`, `boschloo.py` stay as-is. |
| `foe/pretest/operations.py` | 799 | `_math.py` (private helpers), `mde.py`, `sample_size.py`, `power.py`, `conclusions.py`. Existing `pretest/forecasting.py` stays. Optional / lowest priority. |

Not split: bayesian, sequential, forecasting, viz, behavioral, interaction, srm, `data/engine.py` (all < ~650 lines and cohesive). They do get the naming/API treatment below (`operations.py` → `engine.py`, package `__init__` exports).

Each file already has `# ---- #` section headers marking these seams.

## Approach (decided)

Revised 2026-12-03: the "cleanest" option. No shims, no aliases, no deprecation release.

1. **Facade class stays.** The engine class keeps every public method name; bodies move to module-level functions, e.g. `tukey_hsd = staticmethod(_posthoc.tukey_hsd)`. Most methods are already `@staticmethod` (17 in continuous, 12 in frequentist).
2. **The package is the public API.** Every analysis subpackage's `__init__.py` re-exports its public names and declares `__all__`: `from foe.continuous import ContinuousMetricEngine, NegBinFitResult`, `from foe.frequentist import FrequentistEngine, apply_sidak`, `from foe.pretest import PretestEngine, TrafficForecastingEngine`, etc. Module files inside a package are implementation details; consumers (the consumer app, README examples, `r_validation/`) import from the package only. Submodules that are deliberately public as modules stay importable as such (`from foe.frequentist import risk`, `from foe.data.sql import experiments`).
3. **No `operations.py` anywhere.** Split packages get focused modules plus `engine.py` for the class; unsplit packages rename `operations.py` → `engine.py` (matching `foe/data/engine.py`). No shim files are left behind.
4. **`core/models` and `data/sql/experiments` keep their paths.** They become packages whose `__init__` re-exports everything, so `from foe.core.models import ...` and `from foe.data.sql import experiments` are unchanged — those paths are already the clean public API.
5. **Private names are not API.** `PretestEngine._relative_mde` becomes public `relative_mde`, no alias. The consumer app switches to the public name.
6. **Contract test.** Add `tests/test_public_api.py`: for each package, assert `__all__` and that every name the consumer app uses (list below, at its *new* path) imports and has the expected methods. This is what prevents the next accidental break.
7. **One PR per target**, in this order: `core/models` → `data/sql/experiments` → `continuous` → `frequentist` → `pretest` → rename `operations.py` → `engine.py` + `__init__` exports for the unsplit packages. Inside each PR, keep the pure move as its own commit (separate from import fix-ups) so `git blame -C` keeps history.
8. **Release as 2.0.0** (breaking import paths; FOE is at 1.1.0). The consumer app bumps its pin and migrates imports in one PR.

## The consumer's FOE surface (verified 2026-12-03, consumer default branch)

This is what the consumer app uses today, at today's paths. Every name must stay available after the split, at the new paths in "Consumer migration". Method names and behavior must not change.

- **Pin:** the consumer app's `requirements.txt` has `foe[bigquery] @ git+https://github.com/BasLinders/first-order-engine.git@0032739a4c62ddc0172b5c4d0c24b8dde7b0e611. That is the most recent commit.
- `foe.continuous.operations.ContinuousMetricEngine`: `detect_outliers`, `winsorize_series`, `fit_gamma`, `fit_negbin` (the consumer reads `NegBinFitResult.params[0]`), `is_count_kpi`, `run_comparison_suite`, `run_business_case`, `generate_monetary_conclusion`.
- `foe.frequentist.operations`: `FrequentistEngine`, `apply_sidak`; methods `run_synthesis`, `calculate_aggregate_variance_factor`, `estimate_monetary_impact_per_variant`, `generate_monetary_conclusion`.
- `foe.frequentist.risk` imported as a module (`foe_risk`): `assess_risk`, `resolve_prior`, `fpr_at_p_value`, `false_positive_risk`, `false_negative_discovery_rate`, `PRIOR_PRESETS`, `DEFAULT_PRIOR`, `DEFAULT_SENSITIVITY_MODE`. Not being split.
- `foe.pretest.operations.PretestEngine`: `calculate_mde_table`, `calculate_mde_table_continuous`, `calculate_fixed_sample_size`, `calculate_fixed_sample_size_continuous`, `calculate_power_binomial`, `calculate_power_continuous`, `compound_per_visitor_moments`, `get_z_alpha`, `calculate_mde_from_forecast`, and the **private `_relative_mde`**. It becomes public `relative_mde` (no alias); the consumer switches when it migrates.
- `foe.pretest.forecasting.TrafficForecastingEngine`.
- `foe.data.sql.experiments` imported as a module (`_foe_experiments`): `build_baseline`, `build_binomial`, `build_continuous`, `build_sequential`, `build_interaction`, `build_shared_scan_select`, `build_binomial_from_shared_scan`, `build_continuous_from_shared_scan`, `build_autodetect_variants_query`, `build_autodetect_event_names_query`, `build_autodetect_kpi_query`. The new package `__init__` must re-export all of these.
- `foe.data.DataEngine`.
- `foe.core.models`: AlternativeHypothesis, AnalysisUnit, VarianceScaling, BQConnectionConfig, BaselineExtractionParams, BinomialExtractionParams, BusinessCaseInput, ContinuousApproach, ContinuousExtractionParams, ContinuousMetricConfig, DateRange, ExperimentDefinition, ExperimentInput, InteractionExtractionParams, SequentialExtractionParams.
- Not split, but used: `foe.bayesian.operations` (BayesianEngine, LiftPrior, get_lift_prior, mc_margin, prior_prob_positive_lift), `foe.sequential.operations` (SequentialEngine, TestType), `foe.srm.operations.SRMEngine`, `foe.interaction.operations.InteractionEngine`, `foe.behavioral.operations.BehavioralEngine`, `foe.frequentist.boschloo.BoschlooEngine`, `foe.frequentist.confidence.compute_non_inferiority`.
- The consumer app does not subclass any FOE engine.

To re-verify: `grep -rhoE "from foe[a-zA-Z_.]* import [^#]+|import foe[a-zA-Z_.]*" --include=*.py .` in a clone of the consumer app.

## Consumer migration (one consumer PR, after FOE 2.0.0)

Bump the pin to the 2.0.0 commit and rewrite imports:

| Old | New |
|---|---|
| `from foe.continuous.operations import ContinuousMetricEngine` | `from foe.continuous import ContinuousMetricEngine` |
| `from foe.frequentist.operations import FrequentistEngine, apply_sidak` | `from foe.frequentist import FrequentistEngine, apply_sidak` |
| `from foe.frequentist.boschloo import BoschlooEngine` | `from foe.frequentist import BoschlooEngine` |
| `from foe.frequentist.confidence import compute_non_inferiority` | `from foe.frequentist import compute_non_inferiority` |
| `from foe.frequentist import risk as foe_risk` | unchanged |
| `from foe.pretest.operations import PretestEngine` | `from foe.pretest import PretestEngine` |
| `from foe.pretest.forecasting import TrafficForecastingEngine` | `from foe.pretest import TrafficForecastingEngine` |
| `PretestEngine._relative_mde(...)` | `PretestEngine.relative_mde(...)` |
| `from foe.bayesian.operations import ...` | `from foe.bayesian import ...` |
| `from foe.sequential.operations import SequentialEngine, TestType` | `from foe.sequential import SequentialEngine, TestType` |
| `from foe.srm.operations import SRMEngine` | `from foe.srm import SRMEngine` |
| `from foe.interaction.operations import InteractionEngine` | `from foe.interaction import InteractionEngine` |
| `from foe.behavioral.operations import BehavioralEngine` | `from foe.behavioral import BehavioralEngine` |
| `from foe.core.models import ...` | unchanged |
| `from foe.data.sql import experiments` | unchanged |
| `from foe.data import DataEngine` | unchanged |

Smoke test: install the new pin and import every page/utility module of the consumer app.

## Gotchas

- **`tests/test_dependency_boundary.py`**: `ALLOWED_ELSEWHERE` is keyed by file path (e.g. `"continuous/operations.py": {"scipy.stats"}`) and fails on stale entries. When scipy.stats imports move into new files, update the keys in the same PR.
- **Internal `self.` dispatch**: e.g. `_run_gamma_path` calls `self.fit_unit_model`, `_run_heuristic_path` calls `self.tukey_hsd` etc. As free functions these become direct calls. Safe because nothing subclasses the engines, but keep it in mind.
- **Opportunity (optional, aligns with `docs/dev/dependency-reduction.md`)**: welch_anova, eta_squared, tukey_hsd, games_howell, dunn_test are pure statistics and arguably belong in `foe/stats/oneway.py`. Doing this during the continuous split shrinks dependency-reduction steps 6 and 8. If done, it is no longer a pure move — keep it in a separate commit.
- **Possible duplication**: `estimate_monetary_impact_per_variant` / `generate_monetary_conclusion` exist in both continuous and frequentist. Check whether a shared helper makes sense — later, not during the move.
- `build_binomial` (~330 lines) and `build_binomial_from_shared_scan` (~280) are huge single functions; splitting the file doesn't fix that. Out of scope.
- Update the **README repository-structure tree and usage examples** (`from foe.frequentist.operations import ...`) in each PR.
- `tests/` and `r_validation/*.ipynb` import from `operations` paths; rewrite those imports to the package-level paths in the same PR. Only import lines may change in tests. `grep -rn "\.operations" tests r_validation foe README.md` must be empty at the end.
- Internal FOE imports between packages (e.g. one engine importing another) also move to package-level paths; watch for circular imports when an `__init__` imports its `engine.py`.
- `pyproject.toml` coverage `omit` uses per-package globs (`foe/pretest/*` etc.) — still correct after the split.
- `foe/*/__init__.py` files are currently empty (except `foe.data`, `foe.data.sql`, `foe.stats`).

## Concerning first order pipeline

- `BasLinders/first-order-pipeline` (named in FOE's README as a consumer, installs from `@main`) does not currently import FOE. That's a stale repository currently not in use.

## Verification per PR

```bash
pytest -q                       # must pass; only import lines and ALLOWED_ELSEWHERE keys may change in tests
flake8 foe
python -c "from foe.continuous import ContinuousMetricEngine as E; print(E.fit_negbin, E.tukey_hsd)"
# consumer smoke test: in a clone of the consumer app, install this branch and import every page module
pip install -e /path/to/first-order-engine && python -c "import ast,sys; ..."  # or run the Streamlit pages' imports
```

## Git

Work on a feature branch per PR, open as draft PR. Commit the pure move separately from any follow-up cleanup.
