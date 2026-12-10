# Changelog

## Unreleased

### Removed: statsmodels and patsy dependencies

`InteractionEngine.run_interaction_analysis` now fits its binomial GLM with FOE's own IRLS
(`foe/stats/glm.py`, following R's `glm.fit(family = binomial)`) and builds the design matrix
itself (`foe/interaction/design.py`, the same columns and names as patsy's
`~ C(t1) * C(t2) * ...`). This was the last use of both packages, so **`statsmodels` and
`patsy` are no longer dependencies of FOE**. Callers that import them directly need to list
them as their own dependencies.

Results callers may notice:

- **Coefficients and standard errors** are those of the maximum-likelihood fit to ~1e-11
  relative (statsmodels stopped at its convergence tolerance, ~1e-6 to 1e-7). Term names
  (`raw_term`) are unchanged.
- **Separation warning:** a clean fit no longer reports perfect separation. statsmodels flagged
  every saturated fit, and added a divide-by-zero warning, which is also gone. Real separation
  (a variant combination with a 0% or 100% rate) is still reported.
- **Missing variant combinations:** a term the data can't estimate now has a `nan` coefficient
  and standard error, plus a "not estimable" warning. Before, it was reported as coefficient 0
  with standard error 0.
- **Non-convergence:** reported as a warning, with the number of iterations.

Validation: `r_validation/07_interaction_glm.ipynb` compares against R's
`glm(cbind(conv, visitors - conv) ~ t1 * t2, binomial)`; all 93 checks pass.

**Hexkit:** check that Hexkit doesn't import statsmodels or patsy through FOE. If it uses them
itself, add them to its own `requirements.txt`. Any page that shows interaction coefficients
should handle `nan` for terms that can't be estimated.

### Changed: decision-tree route uses a test of means on non-normal data

On the heuristic route (`ContinuousApproach.HEURISTIC`), non-normal data used to go to
Mann-Whitney U (2 variants) or Kruskal-Wallis (3+). Those are rank tests: they ask whether
values in one variant tend to be larger, not whether its average is higher. With equal means
and different shapes they can be highly significant (p = 3e-53 on a synthetic example). On
per-visitor revenue, with mostly zeros, they mostly test conversion. Revenue KPIs almost always
fail the normality check at realistic sample sizes, so this was the usual outcome for revenue.

Non-normal data now goes to **Welch's ANOVA** (a test of means; for 2 variants it equals Welch's
t-test). With 3+ variants the post-hoc is **Games-Howell**, not Dunn. The rank test is still run
and reported as the distribution test, which never names a winner.

| Field | Before (non-normal) | Now |
|---|---|---|
| `test_name` | `Mann-Whitney U` / `Kruskal-Wallis` | `Welch's ANOVA` (`is_normal` is `False`) |
| `test_statistic_name` | `U` / `H` | `F` |
| `effect_size_name` | `rank_biserial` / `eta_squared_h` | `partial_eta_squared` |
| `posthoc_test_name` | `Dunn (Bonferroni)` | `Games-Howell` |
| `distribution_test_name`, `_statistic`, `_p_value`, `_is_significant` | — | the rank test |
| `distribution_effect_size`, `distribution_effect_size_name` (new) | — | `rank_biserial` / `eta_squared_h` |

- The rank test stays the main test, with a warning, when there are fewer than 20 rows (too few
  to test normality) or when Welch's ANOVA can't be computed (e.g. a variant with zero variance).
- The ANOVA, Welch and Negative Binomial branches are unchanged, except that the conclusion now
  names the variant with the highest mean when ANOVA or Welch is significant.
- When only the rank test is significant, the conclusion says the distributions differ (values
  in some variants tend to be larger) and that no winner can be named.
- `generate_continuous_conclusion` has a new optional `distribution_difference` phrase.

On the A/B export from the Gamma bug report, the result is unchanged: not significant (per
visitor p = 0.89, per transaction p = 0.22; before, Mann-Whitney gave 0.06 and 0.32).

Validation: notebook 04 re-implements the new decision tree in R (`oneway.test`, with
`wilcox.test` / `kruskal.test` as the distribution test). It now has 317 checks, all passing.

**Hexkit:** for most revenue KPIs, `test_name` changes from Mann-Whitney U to Welch's ANOVA.
Show `distribution_p_value` alongside, as on the Gamma route, and update any page text that
describes the non-normal branch as non-parametric.

### Changed: Gamma route `p_value` is now a test of means

`run_comparison_suite` with `approach=ContinuousApproach.GAMMA_GLM` used to report a
likelihood-ratio test that gives every variant its own Gamma shape and scale (and conversion
rate per visitor). That test is significant when only the shape or spread of the revenue
distribution differs, even at the same average, so a variant with the same RPV or AOV could
be reported as a significant winner.

`p_value`, `is_significant` and `test_statistic` on the Gamma route now come from a **Wald test
of equal means** in a Gamma GLM with log link and one shared dispersion. The dispersion is the
Pearson estimate, as in R's `glm(family = Gamma(link = "log"))` and statsmodels' GLM.

- `per_transaction` tests the mean order value per variant.
- `per_visitor` tests the mean per visitor (conversion × spend, the two-part hurdle mean),
  with the two parts combined by the delta method.

On the A/B export from the bug report (winsorized, central 99%), the per-visitor p-value goes
from 0.00042 to 0.89, and the per-transaction p-value from 0.00067 to 0.19.

What callers see:

| Field | Before | Now |
|---|---|---|
| `test_name` | `Gamma GLM (Likelihood Ratio Test)` / `Two-Part Hurdle (Likelihood Ratio Test)` | `Gamma GLM (Wald test of means)` / `Two-Part Hurdle (Wald test of means)` |
| `test_statistic_name` | `LR` | `Wald` (chi² with variants − 1 df) |
| `p_value`, `is_significant` | distribution LRT | test of means |
| `posthoc_results` (3+ variants) | LRT vs control, `statistic_name="LR"` | Wald z vs control, `statistic_name="z"` (positive when the treatment's mean is higher), `mean_diff` populated; Bonferroni as before |
| `posthoc_test_name` | `… LRT vs control (Bonferroni)` | `… Wald test of means vs control (Bonferroni)` |

New fields on `ContinuousMetricResult` (all `None` outside the Gamma route):

- `distribution_test_name`, `distribution_test_statistic`, `distribution_p_value`,
  `distribution_is_significant`: the previous LRT, renamed to the distribution test. It answers
  "do the revenue distributions differ in shape or spread?" and is never used to name a winner.
  It is `None`, with a warning, when a variant cannot be fit.
- `gof_p_values`: per variant, the Kolmogorov-Smirnov p-value of its positive values against its
  own fitted Gamma (variants with 20+ positive values). A warning is added when any is below 0.05,
  because the distribution test is sensitive to a misfit. The test of means is not, because its
  dispersion is estimated from the data.

Conclusion text (`conclusion`, `generate_continuous_conclusion`):

- When the test of means is significant, the conclusion names the variant with the highest mean
  instead of "Review the summary statistics to identify the winning group".
- When only the distribution test is significant, it says the distributions differ in shape or
  spread, and that no winner can be named.
- `generate_continuous_conclusion` has new optional parameters `highest_mean_label`,
  `distribution_test`, `distribution_p_value` and `alpha`. Existing calls are unchanged.

Business case:

- `generate_monetary_conclusion` no longer calls an effect significant when its own plausible
  range includes zero. It adds "treat as directional" instead.
- `run_business_case`'s `significance_by_variant` should come from the test of means
  (`is_significant`, or the post-hoc's `is_significant` per variant), never from
  `distribution_is_significant`.

New functions on `ContinuousMetricEngine` (module `foe.continuous.gamma_means`):
`fit_gamma_means`, `gamma_means_test`, `gamma_means_posthoc`, `gamma_goodness_of_fit`. Also new:
`foe.stats.distributions.gamma.cdf` and `foe.stats.goodness_of_fit.ks_one_sample`.

Unchanged: `fit_gamma` / `gamma_mle`, `fit_unit_model` and `run_gamma_posthoc` (the
distribution-test post-hoc, still callable directly).

Validation: `r_validation/04_continuous_metrics.ipynb` checks the test of means, its post-hoc and
the goodness-of-fit p-values against R (`glm`, `ks.test`). It now has 303 checks, all passing.

**Hexkit:** bump the pinned FOE commit, then show `distribution_p_value` next to `p_value` on
the user-level analysis and automation pages. Any text that describes the Gamma route as a
likelihood-ratio test needs updating too.
