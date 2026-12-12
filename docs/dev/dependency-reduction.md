# Dependency Reduction

## Reason

FOE uses a small number of functions from large statistical libraries. Their breadth brings many open issues and behavior changes between versions that FOE doesn't control. To keep control over FOE's correctness, all statistical logic is implemented natively and validated against R. Third-party code is kept only for rigorously tested numerical primitives.

## Plan

### Target state

| Dependency | Status |
|---|---|
| numpy, pandas, pydantic | Keep |
| scipy | Keep, restricted to `scipy.special` and `scipy.optimize` |
| statsmodels, patsy | Remove |
| prophet | Move to optional `forecasting` extra |

Pin upper bounds on the remaining dependencies so upgrades are deliberate and validated.

### Structure

All native statistics are in `foe/stats/`. It is the only package that imports scipy, and only `scipy.special` and `scipy.optimize`. Engines import their statistics from `foe.stats`. `tests/test_dependency_boundary.py` enforces this. Its allowlist of remaining third-party imports must shrink with each step.

### Steps

One PR per step, each validated against `r_validation/`.

| Step | Status |
|---|---|
| 1. Distributions module | Done (#26) |
| 2. Newcombe CI and one-way OLS/ANOVA | Done (#28) |
| 3. OLS with HC3 | Done (#30) |
| 4. NB2 fit | Done (#32) |
| 5. Binomial GLM for interactions | In review |
| 6. Rank and variance tests | To do |
| 7. Boschloo exact test | To do |
| 8. Studentized range | To do |
| 9. prophet | To do |

1. **Distributions module** (`foe/stats/distributions.py`): native `norm`, `chi2`, `f`, `beta` and `gamma` built on `scipy.special`. Route all existing calls through it. `t` follows in step 6, where `ttest_ind` first needs it.
2. **Newcombe CI and one-way OLS/ANOVA** (`foe/stats/proportions.py`, `foe/stats/oneway.py`): replace `confint_proportions_2indep`, `smf.ols` + `anova_lm`, and the studentized residuals in `continuous` and `behavioral`. Fixes the outlier masks, which were misaligned with `df` (or raised) when the KPI or variant label had missing values.
3. **OLS with HC3** (`foe/stats/regression.py`): replace Lin's covariate-adjusted model (now in `foe/frequentist/adjustment.py`); pin values from an independent R implementation in place of the earlier library oracle in `tests/test_frequentist_edge_cases.py`. Fixes failures on column names with spaces, labels with quotes and missing variant labels; a variant fit exactly by its own rows now reports nan instead of a round-off standard error.
4. **NB2 fit** (`foe/stats/mle.py`): group means are the MLE; fit α by its exact 1-D profile likelihood, with the Gamma MLE moved alongside. Replaces the earlier library oracle in `tests/test_continuous.py` with pinned R values. A variant with only zero counts is now always tested (the earlier behavior was inconsistent); only an all-zero sample is unfittable.
5. **Binomial GLM for interactions**: native design matrix and IRLS with explicit separation detection. Removes statsmodels and patsy. A consumer app reads the output, so its contract is preserved:
   - First, add a contract test that pins the current output on fixed inputs: keys, `raw_term` strings, row order, values (1e-8), and the `fit_warnings` text for a separated case. The native version must pass it unchanged.
   - Keep `raw_term` in formula notation (`C(t1)[T.B]:C(t2)[T.B]`) and the current row order.
   - Keep the current reference level: the alphabetically first variant. The consumer app's "first variant listed is the control" text conflicts with this; resolve it separately.
   - Under perfect separation, stop at an iteration cap and return results with the existing `fit_warnings` messages. Do not raise.
   - Add an `is_interaction: bool` field to each result. Derive `term` and `conclusion` from the design-matrix structure instead of parsing names. This fixes mislabeled terms when a variant name contains `:` or `]`. Consumers can then replace a `":" in raw_term` check with `is_interaction`.
   - Done in `foe/stats/glm.py` (IRLS) and `foe/interaction/design.py`; contract in `tests/test_interaction.py`. Two fixes: a clean fit no longer reports perfect separation (the earlier fit flagged every saturated fit, and added a divide-by-zero warning that is gone too), and a term the data cannot estimate (missing variant combinations) is nan with a "Not estimable" warning instead of coefficient 0 and standard error 0.
6. **Rank and variance tests**: native `rankdata`, `mannwhitneyu`, `kruskal`, `levene`, `normaltest`, `ttest_ind`, `chisquare`.
7. **Boschloo exact test**: native implementation.
8. **Studentized range**: implement the distribution and quantile function from the literature (Lund & Lund 1983, Algorithm AS 190; Copenhaver & Holland 1988).
9. **prophet**: move to an optional extra with a lazy import and a clear `ImportError`.
