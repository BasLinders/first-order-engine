# R validation of First Order Engine

These notebooks check the statistics in **First Order Engine (FOE)** against independent R
implementations. Each notebook calls a FOE engine, computes the same quantity in R through
`rpy2`'s `%%R` cells, and compares the two in a pass/fail table. The last cell raises if any
comparison fails, so each notebook also works as a test.

Scope so far: the engines that a Streamlit toolkit built on FOE uses in production. The
"Used for" column shows where each one appears there. Other engines are listed under [Not covered yet](#not-covered-yet).

## Notebooks

| Notebook | FOE engine | Used for | R reference | Checks |
|---|---|---|---|---|
| [01_frequentist_ztest](01_frequentist_ztest.ipynb) | `run_synthesis`'s `standard_error`, the Wald primitives `run_ztest` and `compute_interval_difference`, `apply_sidak`, `estimate_monetary_impact_per_variant`, `run_lin_adjustment` on continuous outcomes (`run_synthesis`'s own test: notebook 13; Lin on binary outcomes: notebook 17) | experiment analysis, small-sample z-test fallback, automation (`run_lin_adjustment` is not used there) | identity-link binomial `glm` (Wald SE = unpooled SE, `dispersion = φ`), `DescTools::BinomDiffCI`, `msm::deltamethod`, `lm` + `sandwich::vcovHC(type = "HC3")` plus the covariate mean's variance from the fitted slopes | 312 |
| [02_boschloo_exact](02_boschloo_exact.ipynb) | `BoschlooEngine` | small sample analysis | `exact2x2::boschloo`, `DescTools::BinomDiffCI(method = "score")` | 60 |
| [03_bayesian_beta_binomial](03_bayesian_beta_binomial.ipynb) | `BayesianEngine.run_probability_analysis`, `run_monetary_projection`, `get_lift_prior` | sequential (revenue overlay), experiment analysis, automation | exact numerical integration of the Beta posteriors with the lift-prior weight, the default N(0, 1) when none is passed (product prior for 3 arms); per-arm-AOV revenue difference at equal traffic, with mean-AOV uncertainty in closed form (Margrabe) | 48 |
| [04_continuous_metrics](04_continuous_metrics.ipynb) | `ContinuousMetricEngine.run_comparison_suite` (heuristic incl. statistics and effect sizes, NB, Gamma, hurdle), native `welch_anova` / `tukey_hsd` / `games_howell` / `dunn_test`, `fit_gamma`, `fit_negbin`, `winsorize_series`, `detect_outliers`, `run_business_case` | automation, user-level analysis, pre-test | `fBasics::dagoTest`, `car::leveneTest`, `anova`, `oneway.test`, `kruskal.test`, `rstatix::kruskal_effsize`, `wilcox.test` (main test below 20 rows, distribution test otherwise), `TukeyHSD`, `rstatix::games_howell_test`, `dunn.test`, `MASS::glm.nb`, `MASS::theta.ml` (exact NB2 profile, incl. an all-zero variant), Poisson GLM LRT (underdispersed counts), `MASS::fitdistr`, exact Gamma MLE, `glm(family = Gamma(link = "log"))` + log-link binomial `glm` (Gamma test of means), `ks.test`, `rstandard`, `msm::deltamethod` | 317 |
| [05_pretest_planning](05_pretest_planning.ipynb) | `PretestEngine` sample size, power, MDE tables (static and forecast), RPV moments | pre-test analysis, automation | `TrialSize::TwoSampleProportion.Equality`, `power.prop.test`, `TrialSize::TwoSampleMean.Equality`, `pwr::pwr.norm.test`, simulation of the unpooled z-test, root-found CV-constant sample size; with three or more variants Dunnett's level computed in R (`validation_helpers.DUNNETT_R`) for conversion metrics and Bonferroni's for continuous ones | 121 |
| [06_sequential_msprt](06_sequential_msprt.ipynb) | `SequentialEngine` LLR, boundaries, power, `process_test_trajectory` → `always_valid_p_value`, `ci_diff_low`, `ci_diff_high` | sequential analysis; sequential p-values and intervals (C1.17) | numerical integration of the mixture likelihood ratio, `pwr::pwr.norm.test`; the always-valid interval by `uniroot` on that integral at the restricted rates (`optimize` on the constrained binomial likelihood), intersected over the looks | 309 |
| [07_interaction_glm](07_interaction_glm.ipynb) | `InteractionEngine.run_interaction_analysis` | interaction analysis | `glm(cbind(conv, visitors - conv) ~ t1 * t2, binomial)` | 93 |
| [08_relative_lift_intervals](08_relative_lift_intervals.ipynb) | `compute_relative_interval` (Fieller) / `run_lin_adjustment` → `ci_relative`, `compute_mover_relative_interval` | relative-lift intervals (new in C1.5; `run_synthesis`'s score interval since C1.10: notebook 13; `BoschlooEngine`'s exact interval: notebook 16) | base R only: Wald test of $p_1 - R p_0 = 0$ inverted with `uniroot` (Fieller); `lm` with HC3 from `hatvalues` and the covariate mean's term, plus the same inversion with the covariance term (Lin); Wilson limits from `prop.test(correct = FALSE)` combined on the log scale, and the worked example published with the method (MOVER) | 40 |
| [09_group_sequential_boundaries](09_group_sequential_boundaries.ipynb) | `foe.stats.group_sequential.boundaries`, `GSDEngine.lan_demets_alpha_spent`, `process_test_trajectory`; `repeated_p_value`, the repeated interval (`ci_diff_*`, `ci_relative_*`) | group-sequential boundaries (fixed in C1.8) | base R only: each boundary solved with `uniroot` on the exit probability from nested adaptive quadrature (`integrate`) of the conditional normal densities; spending, Šidák level and information rebuilt from the counts; false-positive rate simulated with `rnorm` and `rbinom`; published tables (Reboussin et al. 1996) ; repeated p-values by `uniroot` over the level on those boundaries; repeated intervals from the skewness-corrected score solved with `uniroot` at the restricted rates (`optimize`) | 227 |
| [10_score_statistic](10_score_statistic.ipynb) | `foe.stats.score` (`two_sample_score_z`, `one_sample_score_z`, `corrected_score`), the `GSDEngine` test statistic | group-sequential test statistic (fixed in C1.9) | base R only: eq. (3) of the skewness-corrected score solved directly with `uniroot`; the restricted estimate by `optimize` on the binomial likelihood; exact one-look false-positive rates by enumerating every outcome with `dbinom` and a Newton iteration for the statistic; four-look two-sample group-sequential rates with boundaries by nested quadrature and `rbinom` paths; exact four-look one-sample rates (`dbinom`, `convolve`) | 818 |
| [11_exact_calibration](11_exact_calibration.ipynb) | the exact calibration cells of `run_synthesis` and `BoschlooEngine` (`tests/calibration/test_fixed_horizon.py`, `tests/calibration/test_boschloo_exact.py`) | calibration (C1.3) | base R only: enumeration with `dbinom`; the skewness-corrected score test (restricted estimates by bisection on the likelihood, Laud's root of eq. (3)), every table's exact unconditional p-values at the true value for Boschloo's intervals (Miettinen–Nurminen score with restricted estimates by bisection, R's own ordering, the suite's 1,000-point nuisance grid); every table's Boschloo p-value from its definition (`phyper`, supremum over the common rate on a grid refined by `optimize`) | 480 |
| [12_continuous_calibration](12_continuous_calibration.ipynb) | the continuous-metric calibration cells (`tests/calibration/test_continuous_metrics.py`): the heuristic route with the lognormal test of means, the Gamma and hurdle Welch tests with a dispersion per arm, Welch's test on counts, Games-Howell, Tukey–Kramer, the monetary and lognormal intervals, winsorizing caps, Lomax cells; the engine's lognormal test of means (`foe.continuous.lognormal`) on 12 data sets, its overall test included | calibration (C1.3), continuous tests of means (C1.11) | base R only: `oneway.test`, Levene's test by `lm`, the D'Agostino–Pearson test from its formulas, `glm(family = Gamma(link = "log"))`, Welch's test from its definition, Krishnamoorthy and Mathew's generalized variable with R's own draws (`rnorm`, `rchisq`) and its Table 1 limits, `qtukey`, `quantile`; nine cells simulated with R's own draws (`rlnorm`, `rbinom`, `rnbinom`, and Lomax by inversion of `runif`) | 209 |
| [13_fixed_horizon_score](13_fixed_horizon_score.ipynb) | `run_synthesis` → `p_value`, `is_significant`, `ci_diff`, `ci_relative`; `foe.stats.score.score_interval_difference`, `score_interval_ratio` | fixed-horizon test of conversion rates (fixed in C1.10) | base R only: the restricted estimates by `optimize` on the binomial likelihood, eq. (3) of the skewness-corrected score by `uniroot` at each parameter value, the limits by `uniroot`; eq. (2) as a cross-check where no arm is at 0%; the intervals published in Laud (2017), Table 2 | 732 |
| [14_lin_calibration](14_lin_calibration.ipynb) | the calibration cells of `run_lin_adjustment` and the reduction factor (`tests/calibration/test_lin_adjustment.py`): the per-arm arrays from rows and from (sessions, converted) counts, `run_lin_adjustment` (effect, standard error, p-value, `ci`, `ci_relative`), the raw φ of `calculate_aggregate_variance_factor`, the CUPED ratio as φ in `run_synthesis` | calibration (C1.3), the covariate mean's variance (C1.13) | base R only: `lm(y ~ arm * xc)` with HC3 from `hatvalues` and the model matrix plus the covariate mean's term (binary p-values and intervals: notebook 17), Fieller's limits from the quadratic with the arms' covariance, φ from its definition, exact rates by `dbinom` enumeration; four cells simulated with R's own draws (`rnorm`, `rlnorm`, `rbinom`) | 232 |
| [15_bayesian_calibration](15_bayesian_calibration.ipynb) | the calibration cells of the Bayesian decision rules (`tests/calibration/test_bayesian_rules.py`): `prob_beat_control` by quadrature with the default prior, history split by visitors, the pre-C1.15 shared informed prior and lift priors, the decision regions found by bisection, the exact "Strong Winner" and "Clear Loser" rates; `run_probability_analysis` at 1,000,000 draws | calibration (C1.3), the default lift prior and history split (C1.15) | base R only: nested `integrate` of the Beta posteriors (`dbeta`) with the lift prior's weight, each arm's prior written out; the probability on both sides of the 60 crossings with the most weight per design; rates from `dbinom` and `pbinom`; three cells simulated with R's own draws (`rbinom`) | 146 |
| [16_boschloo_intervals](16_boschloo_intervals.ipynb) | `BoschlooEngine` → `ci_diff`, `ci_relative`; `foe.stats.exact_unconditional` (`tail`, `interval`), `compute_exact_intervals` | small-sample analysis, exact unconditional intervals (C1.10) | base R only: restricted estimates by bisection on the binomial likelihood, the Miettinen–Nurminen score of every table, the supremum over the nuisance rate on a 400-point grid refined by `optimize`; R's tail on both sides of every FOE limit; Šidák in R; Agresti & Min (2001), Table 3 | 288 |
| [17_lin_score](17_lin_score.ipynb) | `run_lin_adjustment` on binary outcomes → `p_value`, `is_significant`, `ci`, `ci_relative`; `foe.stats.regression_score` (`binary_arm`, `lin_score_z`); the calibration suite's `_binary_arm` and `_score_z` | Lin's adjustment with unequal arms (C1.13) | base R only: the restricted fit by `lm` on the design with the restriction substituted, each arm's weights from its `lm` design, the residual variance and third moment of 0/1 data at the restricted fit plus the covariate mean's term, eq. (3) of the skewness-corrected score by `uniroot` on its decreasing branch, the limits by `uniroot`; four cells simulated with R's own draws (`rpois`, `rbinom`) | 291 |
| [18_bayesian_priors](18_bayesian_priors.ipynb) | `foe.bayesian.priors` (`arm_priors`, `mc_standard_error`), `run_probability_analysis` → `prior_alphas`, `prior_betas`, `prob_beat_control_mc_se` | history split by arm and the Monte Carlo standard error (C1.15) | base R only: each arm's prior from its formula and its shrinkage fraction; R's Beta draws (`rbeta`) weighted with `dnorm`, the self-normalised estimate and its standard error; the standard deviation over 300 R seeds | 33 |
| [19_bayesian_reliability](19_bayesian_reliability.ipynb) | `run_probability_analysis` → `prob_beat_control`, `prob_beat_control_mc_se`; the reliability module's small-effect world | reliability of the reported probabilities (C1.7) | base R only: experiments drawn from the joint prior with `set.seed`, `rbeta` and `rbinom` (lift prior by rejection); the exact posterior probability on a grid (checked against `integrate`); the true share per bin against its mean; the share right among reports of 95% or more in a world of small effects | 38 |
| [20_tail_sample_size](20_tail_sample_size.ipynb) | `PretestEngine.calculate_tail_sample_size`, `sample_skewness`, `skewness_growth_ratio`, `calculate_fixed_sample_size_continuous(allocation=...)` | sample size from the tail of historical data (C1.12) | base R only: Gong et al.'s first-order coefficient written out for general arms and evaluated with `qnorm`/`dnorm`; $m_3/m_2^{3/2}$ on R's `rlnorm`/`rgamma` histories; the unequal-allocation z-test size; Welch's $t$ with `qt` on 20,000 null experiments per cell drawn by R at the planned sizes | 134 |
| [21_sample_tests](21_sample_tests.ipynb) | `foe.hypothesis`: `test_rate` (score, exact, mid-p), `test_mean` (t-test from values and from summaries; the lognormal route), `test_paired_rates` (Tango, exact, mid-p), `test_paired_means` | tests on one sample and on paired samples (C8.1) | base R only: `binom.test`, `pbinom`, `dbinom` and `qbeta` for the exact and mid-p tests and limits (mid-p limits by `uniroot`); Laud's eq. (3) solved as a quadratic, inverted with `uniroot`; `t.test` (one-sample and `paired = TRUE`); `mcnemar.test(correct = FALSE)` and `binom.test(b, b + c)`; Tango's restricted estimate and statistic written out, inverted with `uniroot`; eq. (2.5)'s generalized variable on 400,000 `rnorm`/`rchisq` draws, within Monte Carlo error | 4738 |
| [22_lift_prior_history](22_lift_prior_history.ipynb) | `estimate_lift_prior` → `weights`, `log_likelihood`; `run_probability_analysis` under a `MixtureLiftPrior` → `prob_beat_control`, `prob_beat_control_mc_se`, `n_samples` | a lift prior estimated from past experiments (C1.16); posterior draws under prior-data conflict (C1.20) | base R only: past experiments drawn with `set.seed`, `rnorm`, `rt` and `rbinom`; the marginal likelihood written out with `dnorm`, the optimality conditions of the concave likelihood on the simplex, `optim` (BFGS on softmax weights) never higher; the exact posterior probability on a grid with the mixture density, refined near 0 (1,600 against 3,200 points); a one-scale mixture against `dnorm`; the same grid for experiments far outside a fitted prior, with no `low_effective_sample_size` | 145 |
| [23_ratio_metrics](23_ratio_metrics.ipynb) | `run_comparison_suite` with `unit_col` → `summary_stats` (ratio, se), `test_statistic`, `p_value`, `mean_comparisons`, `posthoc_results`; `ratio_test_from_sums`; per visitor, `summary_stats` after summing rows per unit | ratio metrics with the delta method (B1) | base R only: `lm` on the order rows with the cluster-robust sandwich written out by hand; `pnorm`, `qnorm`; Fieller's quadratic by `polyroot`; `p.adjust(method = "bonferroni")`; `aggregate`/`tapply` sums per unit; null experiments drawn by R (`rgeom`, `rpois`, `rnorm`) with R's own z decisions | 254 |
| [24_sequential_means](24_sequential_means.ipynb) | `SequentialEngine.process_mean_trajectory` → `estimate`, `variance`, `llr`, `status`, `always_valid_p_value`, `ci_diff_low`, `ci_diff_high` (mean per visitor and ratio of totals); `GSDEngine.process_mean_trajectory` → `z_score`, the first `z_bound`, `status`, `ci_diff_*`, `ci_relative_*`; both with a pre-period covariate (Lin's adjustment); `BayesianEngine.run_mean_analysis` → `route`, `prob_beat_control`, with `foe.bayesian.means.posterior` and `dagostino_k2` | sequential tests of means and ratio metrics, regression adjustment in them, and the Bayesian model for means (B2) | base R only: `mean`, `var` on R's per-visitor values; the mixture likelihood ratio by `integrate`, inverted by `uniroot` and intersected over the looks; `lm` on order rows with the cluster-robust sandwich written out by hand; the first boundary from the spending function's upper tail (`pnorm`, `qnorm`); Fieller's quadratic by `polyroot`; null trajectories drawn by R with R's own crossing decisions; `lm(y ~ arm * I(w - wbar))` and per-arm `lm(y ~ w)` with the residual variances and the population term written out, Fieller's quadratic with the arms' covariance; the Normal-Inverse-χ² posterior and D'Agostino's K² written out, P(beat control) by `integrate` over the t posteriors or from R's own draws of the hurdle model | 973 |
| [25_metric_roles](25_metric_roles.ipynb) | `foe.stats.multiple_testing` (`holm`, `benjamini_hochberg`, `benjamini_yekutieli`, `e_bh`); `analyze(secondary=...)` → `SecondaryMetric` (`effects`, `adjusted_p_values`, `significant`, `gated`) and the serial gate (`metric_gate`); `analyze(guardrails=...)` → `GuardrailMetric` (`effects`, `outcomes`, `harm_shown`, `alpha`), the `guardrail_inconclusive` flag and the recommendation's guardrail rule; the mSPRT's `e_value`; `analyze(rope=...)` → `RopeCheck`, `SecondaryMetric.rope_status` and the recommendation's ROPE rule; `BayesianResult.ci_relative`, `ci_diff`, `ci_tail` | secondary and guardrail metrics with corrections across metrics (B3), the region of practical equivalence (B4), the serial gate from the primary to the secondaries (C2.2) | base R only: `p.adjust` (`holm`, `BH`, `BY`) on R's random vectors with ties and `NA`; e-BH's rejection set written out from its definition, and `p.adjust(1 / e, "BH")`; R's counts (`rbinom`) with the relative estimate and Dunnett's level computed in R; the guardrail outcomes, the turned-around interval of a lower-is-better metric and the recommendation rule written out; the mixture likelihood ratio by `integrate` at the last look; the ROPE statuses and decision 11 written out on the comparison's own interval; the Bayesian equal-tailed interval's ends against the exact posterior quantiles (nested `integrate` over the Beta posteriors with the lift prior's weight, inverted by `uniroot`); the gate written out on the primary's score test (`prop.test` with the factor N/(N−1)) at Dunnett's level | 12979 |
| [26_dunnett](26_dunnett.ipynb) | `foe.stats.dunnett.dunnett_critical`; `apply_dunnett`; `run_synthesis`, `run_lin_adjustment` and `assess_result_risk` → `alpha_per_comparison`, `alpha`, `correction`, `is_significant` | Dunnett's single-step test across challengers (C2.1) | base R only: the coverage integral by `integrate`, split where the integrand steps, and the critical value by `uniroot` (`validation_helpers.DUNNETT_R`); the published critical values for ν = ∞; the coverage on 10⁶ draws of the joint normal by `chol` and `rnorm`; R's counts (`rbinom`) and the decision p < level written out | 954 |
| [27_compliance](27_compliance.ipynb) | `analyze(exposure=...)` → `ComplierEffect` (`estimate`, `wald_se`, `ci`, `ci_bounded`, `ci_relative`, `ci_relative_bounded`, `complier_share`, `first_stage_f`, `complier_rate_control`, `complier_rate_variant`, `alpha_side`), the `weak_instrument` and `relative_interval_unbounded` flags | the effect on the users who received the change, with assignment as the instrument (C2.4) | base R only: unit-level rows rebuilt from R's counts (`rmultinom`); two-stage least squares written out with `solve` and its HC0 sandwich by hand; the first stage and reduced form by `lm`; the inverted test's quadratic solved by `polyroot` with variances and covariances from the rows; Dunnett's per-comparison level computed in R | 1800 |
| [28_trigger](28_trigger.ipynb) | `analyze(dilution=...)` → `DilutedEffect` (`trigger_rates`, `imbalance_statistic`, `imbalance_p_value`) and per challenger `DilutedEstimate` (`trigger_rate`, `triggered_effect`, `estimate`, `se`, `ci`, `estimate_relative`, `ci_relative`, `ci_relative_bounded`, `alpha_side`, `complement_effect`, `complement_p_value`); the SRM check on the assigned users; the `trigger_imbalance` and `trigger_complement_effect` flags and the gated recommendation | the site-wide effect of a change analysed on the triggered users (C2.5) | base R only: counts drawn with `rmultinom`; the estimate and its delta-method variance written out; Fieller's quadratic solved by `polyroot`; `chisq.test(correct = FALSE)` on the arms × (triggered, not) table and `chisq.test` on the assigned users; the skewness-corrected score test written out and solved by `polyroot`; Dunnett's per-comparison level computed in R | 2057 |
| [29_regression_adjustment](29_regression_adjustment.ipynb) | `run_lin_adjustment` with several covariates → `LinAdjustmentRow` (`absolute_lift`, `std_err`, `p_value`, `ci`, `relative_lift`, `ci_relative`, `alpha`, `variance_ratio`, `covariates`, `covariate_imbalance_p_value`); the missingness indicators; the `covariate_imbalance`, `covariate_leakage_suspected` and `many_covariates` flags | regression adjustment with several covariates (B5/C3.1) | base R only: the interacted regression by `lm.fit` on a design built in R, missingness indicators built in R; HC3 written out from the hat values with the covariate means' term; Fieller's quadratic by `polyroot`; the binary score's restricted fit as constrained least squares (`solve`), its quadratic by `polyroot`, evaluated at FOE's interval limits; `mahalanobis` with the pooled covariance and `pchisq`; the control's R² by `lm`; Dunnett's level computed in R | 954 |
| [30_mean_comparisons](30_mean_comparisons.ipynb) | `run_comparison_suite` → `mean_comparisons` (`ci_low`, `ci_high`, `ratio_ci_low`, `ratio_ci_high`, `p_value`) on the Welch, pooled and Gamma routes; the lognormal pairs' `p_value`; `analyze(secondary=...)` → `adjusted_p_values` | each challenger's mean against the control's (C1.21) | base R only: `t.test`, `lm` with `confint`, intercept-only `glm` fits per variant, Fieller's limits by `uniroot`, the generalized variable from `rnorm` and `rchisq`, `p.adjust` | 1275 |
| [31_mean_test_from_sums](31_mean_test_from_sums.ipynb) | `ContinuousMetricEngine.mean_test_from_sums` → `p_value`, `is_significant`, `ci_diff`, `ci_relative`, `check_p_value`, `route` | a mean per visitor tested from sums (A12) | base R only: values drawn and summed in R; `t.test` one-sided and two-sided at Bonferroni's level, Fieller's limits by `uniroot`, D'Agostino's K² written out, the generalized variable from `rnorm` and `rchisq` (10⁶ draws) | 1645 |
| [32_aa_checks](32_aa_checks.ipynb) | `aa_check` → `srm`, `metrics` (Welch's test, Holm), `smallest_detectable_loss`, `resampling`; `check_units` → `blank_outcomes` | checking an A/A test (A7, A8) | base R only: rows drawn and summed in R; `chisq.test`, `t.test`, `p.adjust`, Boschloo's test written out from `dhyper` and `dbinom`, `pchisq(ncp = )` by `uniroot` and `rmultinom`, `prop.test`, `binom.test`, and R's own reassignments with `sample` | 496 |
| [33_cross_fitted_adjustment](33_cross_fitted_adjustment.ipynb) | `run_ml_adjustment` → `MLAdjustmentRow` (`absolute_lift`, `std_err`, `p_value`, `ci`, `variance_ratio`, `prediction_r2`, `covariate_imbalance_p_value`); `foe.stats.learners` (`RidgeRegression`, `GradientBoosting`) | cross-fitted machine-learning adjustment (C3.2) | base R only: ridge regression by `solve` with the cross-validation score from the fit's matrix; boosted trees grown by recursion over every split point on the raw values; the out-of-fold predictions on FOE's folds, centred and averaged in R; the regression, HC3 and the binary score as in notebook 29 | 228 |

All 32630 checks pass on the committed runs (R 4.6.2, rpy2 3.6.9, scipy 1.18.1, statsmodels 0.15.0,
FOE at commit `904170a`; notebook 03 re-run after the mean-AOV uncertainty change; notebook 04
re-run on Windows with R 4.6.1 for the native post-hocs and outlier helpers, and again (R 4.6.1,
scipy 1.18.1, statsmodels 0.15.0) for the underdispersed NB case, and again (R 4.6.1, rpy2 3.6.9, scipy 1.16.3, statsmodels
0.14.6) for the studentized-residual outlier rule and its 90/10 case; notebook 01 re-run (R 4.6.2,
rpy2 3.6.9, sandwich 3.1.3) after Lin's adjustment moved to native OLS with HC3; notebook 04
re-run (R 4.6.2, MASS 7.3.66) after the NB2 fit moved to the exact native profile likelihood, and again
(R 4.6.2, rpy2 3.6.9, scipy 1.18.1, car 3.1.5) after the Gamma route's `p_value` became the test of means, and again after the heuristic
path's non-normal branch moved to Welch's ANOVA with the rank test alongside; notebook 07
re-run (R 4.6.1, rpy2 3.6.9) after the interaction GLM moved to native IRLS, without statsmodels;
notebook 08 added and run on Windows with R 4.6.1, base R only, with the `sitecustomize.py`
workaround below; notebook 09 added and run the same way; notebook 10 added and run the same way,
with R 4.6.1 and rpy2 3.6.9; notebook 11 added and run the same way; notebook 12 added and run the same way, in
about a minute; for C1.10 (R 4.6.1, rpy2 3.6.9) notebook 13 added (about 6 s), notebooks 01 and
08 re-run after their checks moved to the Wald and Fieller primitives, and notebook 11 re-run with
the score test in its fixed-horizon section (that section takes about 10 s; the whole notebook
about 22 minutes, almost all in the unchanged Boschloo rejection regions); notebook 05's text
changed only, not re-run, as `TrialSize` is not installed on that machine; for C1.11 (R 4.6.1,
rpy2 3.6.9, scipy 1.16.3) notebook 12 re-run with the new tests, the lognormal oracle and the
Lomax cells (about 100 s), and notebook 04's sections 2–3 (Welch on counts, the Gamma Welch test)
re-run; its section 1 (the heuristic route, now with the lognormal test) needs `fBasics`, `car`,
`rstatix` and `dunn.test`, not installed on that machine, and is to be re-run where they are; notebook 12
re-run again, about 90 s, after the lognormality check moved to a Šidák level per arm, which
notebook 04's section 1 now also uses); for the Lin calibration slice (R 4.6.1, rpy2 3.6.9,
scipy 1.16.3, NumPy 2.3.5) notebook 14 added and run the same way, about 30 s, with R's `bin\x64`
folder on `PATH` and `R_HOME` set so that base R's `stats` package loads; for the Bayesian
calibration slice (R 4.6.1, rpy2 3.6.9, scipy 1.16.3) notebook 15 added and run the same way, about
30 s; for C1.10's Boschloo intervals (R 4.6.1, rpy2 3.6.9) notebook 16 added and
run the same way (about 75 s), notebook 08 re-run with its MOVER checks on the primitive (40 checks;
the four checks of the engine's MOVER method name are gone), and notebook 11 re-run with the exact
interval tails in its Boschloo section (480 checks; about 23 minutes, almost all in the unchanged
rejection regions); for C1.13 (R 4.6.1, rpy2 3.6.9, scipy 1.16.3, NumPy 2.3.5) notebook 17 added
and run the same way (about 15 s), and notebooks 01 (312 checks; its binary Lin scenarios moved to
notebook 17), 08 (40) and 14 (232; its binary cells on R's draws moved to notebook 17) re-run with
the covariate mean's term; for C1.15 (R 4.6.1, rpy2 3.6.9, scipy 1.16.3, NumPy 2.3.5) notebook
18 added and run the same way (about 10 s), notebook 15 rebuilt for the default lift prior and the
history split (146 checks, about 45 s) and notebook 03 re-run with the default lift prior in its
references (48 checks; its three-arm reference without a lift prior is now the weighted one). For C1.7 (R 4.6.1, rpy2 3.6.9, scipy 1.16.3, NumPy 2.3.5) notebook 19 added and run the
same way (38 checks, about 3 minutes); for C1.12 (R 4.6.1, rpy2 3.6.9, scipy 1.16.3, NumPy 2.3.5) notebook 20 added and run
the same way (134 checks, about 30 s); for C8.1 (R 4.6.1, rpy2 3.6.9, scipy 1.16.3, NumPy 2.3.5) notebook 21 added and
run the same way (4738 checks, about 5 s), with the repository root on `PYTHONPATH` so that the kernel
imports the working tree; for C1.16 (R 4.6.1, rpy2 3.6.9, scipy 1.16.3, NumPy 2.3.5) notebook 22 added
and run the same way (91 checks, about 2 minutes); for B1 (R 4.6.1, rpy2 3.6.9, scipy 1.16.3, NumPy 2.3.5)
notebook 23 added and run the same way (254 checks, about 15 s); for C1.20 (R 4.6.1, rpy2 3.6.9, scipy 1.16.3,
NumPy 2.3.5) notebook 22 re-run with a part D for prior-data conflict (145 checks, about 7 minutes); for C1.17 (R 4.6.1,
rpy2 3.6.9, scipy 1.16.3, NumPy 2.3.5) notebooks 06 and 09 re-run with sequential p-values and intervals
(309 checks, about 10 s, and 227 checks, about 1.5 minutes); for B2's sequential tests (R 4.6.1, rpy2
3.6.9, scipy 1.16.3, NumPy 2.3.5) notebook 24 added and run the same way (596 checks, about 20 s), and
notebook 09 re-run after the first look's boundary moved to the upper-tail quantile (227 checks, about
1.5 minutes); for B2's regression adjustment (R 4.6.2, rpy2 3.6.9 in ABI mode, scipy 1.18.1, NumPy
2.5.4) notebook 24 re-run with a part E (870 checks, 274 of them new, about 10 s); for B2's Bayesian model
for means (the same versions) notebook 24 re-run with a part F (973 checks, 103 of them new, about
10 s); for B3 (the same versions) notebook 25 added and run the same way (11029 checks, about 5 s); for B4 (the same versions)
notebook 25 re-run with parts F and G (12259 checks, 1230 of them new, about 6 s); for C2.1 (R 4.6.1, rpy2
3.6.9, scipy 1.16.3) notebook 26 added and run the same way (954 checks, about 20 s), and notebooks 01
(312 checks), 11 (480), 13 (732), 14 (232), 17 (291) and 25 (12259) re-run with Dunnett's level computed
in R (`validation_helpers.DUNNETT_R`) in place of Šidák's for the score test and Lin's adjustment; for C2.2 (the same versions) notebook 25 re-run with
the gate off in part C and a part H for the gate (12979 checks, 720 of them new, about 10 s), and notebook 05
re-run with Dunnett's level for the binomial planner with three or more variants (121 checks); for C2.4 (the same
versions) notebook 27 added and run the same way (1800 checks, about 2 s); for C2.5 (the same
versions) notebook 28 added and run the same way (2057 checks, about 1 s); for B5/C3.1 (the same
versions) notebook 29 added and run the same way (882 checks, about 1 s); for C1.21 (R 4.6.1) notebook 30 added and
run the same way (1275 checks, about 25 s), and notebooks 12 (209), 23 (254) and 25 (12979) re-run
without a change; for A7 (R 4.6.1) notebook 32 added and run the same way (496 checks, about 15 s); for C3.1b (R 4.6.1) notebooks 17
(291 checks) and 29 (954 checks, 72 of them new, at a low conversion rate) re-run with the new variance of the binary score;
for C3.2 (R 4.6.1) notebook 33 added and run the same way (228 checks, about 2 s).

### Tolerances

Most checks agree to 1e-6 relative or better. The looser ones are deliberate:

- **Boschloo p-values** (abs 5e-4): scipy and exact2x2 each search for the nuisance-parameter
  maximum numerically, on different grids.
- **Bayesian quantities** (abs 3e-3 on probabilities, 2–3% relative on expectations): FOE uses
  Monte Carlo and R uses exact integration, so the gap is Monte Carlo error. With 1M draws the
  observed differences are about 0.1%.
- **RPV moments** (1%): checked against a simulated sample.
- **Two-sided MDE** (1e-4 relative): FOE's closed form leaves out the far rejection tail.
- **Games-Howell adjusted p** (abs 5e-4): `rstatix::games_howell_test` rounds `p.adj` to 3
  decimals. The unrounded p is also recomputed with `ptukey` and checked to 1e-5 relative.
- **NB LR on underdispersed counts vs `glm.nb`** (1e-3 relative): `glm.nb` stops at its iteration
  limit with θ ≈ 7×10⁴ instead of ∞. The tight reference there is the Poisson GLM LRT (1e-5).
- **Gamma goodness-of-fit KS p** (1e-6 relative): R's `ks.test(exact = FALSE)` sums the asymptotic
  Kolmogorov series to `tol = 1e-6`.

## What the validation turned up

None of these is a bug in FOE (the ones that were, `fit_gamma`'s precision and the NB test on
underdispersed counts, are fixed), but each one matters for reading or extending the results:

- **Underdispersed counts put the NB fit at the Poisson boundary.** Items per order (always ≥ 1)
  usually has variance below its mean. NB2's α then goes to its lower bound, and statsmodels
  returns NaN standard errors because the Hessian is singular in α alone. FOE used to read that
  as an unfittable model and report p = 1. It now checks identification on a Poisson fit with
  the same design, reports `dispersion_alpha = 0.0`, and matches the Poisson GLM LRT
  (notebook 04, §2b). `MASS::glm.nb` warns "iteration limit reached" on the same data.

- **`run_comparison_suite` with `unit = per_transaction` (the config default) drops zero rows
  before any test**, including the Negative Binomial count test. For "items per order" that is
  correct. For a per-visitor count KPI with real zeros, use `unit = per_visitor`. With the
  default, the NB is fit to positive counts only and gives a different answer (notebook 04, §2).
- **`ContinuousMetricEngine.fit_gamma` solves the exact Gamma MLE; `MASS::fitdistr` does not.**
  `fitdistr` is off by about 0.1% in the shape parameter, enough to move Gamma LRT p-values, so
  notebook 04 uses the exact MLE as the reference. `fit_gamma` used to run a general-purpose
  optimiser that stopped short of the maximum on about 18% of random samples (shape off by up to
  1.5%, log-likelihood up to 0.7 low). It now solves the profile equation
  `log k − ψ(k) = log x̄ − mean(log x)` with Brent's method and matches the R reference to 1e-10.
  On 200 random two-arm Gamma tests, that moved LRT p-values by up to 0.04 and changed no
  verdict at α = 0.05.
- **rstatix's Games-Howell `se` is on the studentized-range scale**, √((s₁²/n₁ + s₂²/n₂) / 2),
  so its `estimate / se` is q, not Welch's t. FOE reports t (= q / √2).
- **η²_H is clamped to [0, 1]**, as `rstatix::kruskal_effsize` does. The raw formula
  (H − k + 1) / (n − k) goes negative when H < k − 1, that is, when there is no effect at all.
- **Mann-Whitney exact vs asymptotic:** scipy's `method="auto"` switches to the exact test when
  either arm has ≤ 8 rows and there are no ties. R's `wilcox.test` uses a different rule, so the
  R side reproduces scipy's.
- **`pwr.norm.test` solved for the effect size** uses a loose internal tolerance (~1e-4). Notebook
  05 inverts its power function with a tight `uniroot` instead.

## Setup

Run these from the repository root.

1. **Install R** (≥ 4.3). The CRAN installer from <https://cran.r-project.org> ships binary
   packages and is the easiest route. With Homebrew R (`brew install r`) packages compile from
   source and also need `brew install openssl@3 nlopt pkgconf`.
2. **Install the R packages:**
   ```bash
   Rscript r_validation/install_r_packages.R
   ```
3. **Install FOE with the `validation` extra.** This installs the working tree in editable
   mode, so the notebooks always test the code you have checked out, plus Jupyter and `rpy2`:
   ```bash
   pip install -e ".[validation]"
   ```
   `rpy2` finds R through `R_HOME` or `R` on your `PATH`.

**Windows:** with rpy2 3.6.9 and no Rtools, `R CMD config --ldflags` prints nothing (it needs
`make`), and rpy2 fails with an `IndexError` in `rpy2.situation._get_r_cmd_config` instead of
falling back to its built-in DLL search. Installing Rtools should avoid it. Without Rtools,
a `sitecustomize.py` in your virtualenv that turns that `IndexError` into
`subprocess.CalledProcessError` lets rpy2's fallback run. Also, one-line `%R` magics must
quote R strings with single quotes: on Windows, IPython strips double quotes from magic
arguments.

## Running

Interactively:

```bash
cd r_validation && jupyter lab
```

Headless, as a test run (fails on the first notebook with a mismatch):

```bash
cd r_validation
for nb in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb" || break; done
```

Run from inside `r_validation/` so the notebooks can import `validation_helpers.py`.

## Planned checks

Oracles for the items in [the roadmap](../docs/dev/roadmap.md). Each item gets its check in the PR
that implements it. Oracle packages are named here and nowhere else in the repository.

| Item | Oracle |
|---|---|
| C1.5 relative-lift intervals | Done in notebook 08 (base R). Log-ratio interval, when it is in scope: `DescTools::BinomRatioCI(method = "katz.log")` |
| C1.8 group-sequential boundaries | Done in notebook 09 (base R) |
| C1.9 skewness-corrected score | Done in notebook 10 (base R) |
| C1.3 exact calibration rates (fixed-horizon z-test, Boschloo) | Done in notebook 11 (base R) |
| C1.3 continuous-metric calibration | Done in notebook 12 (base R) |
| C1.10 fixed-horizon score test and intervals | Done in notebook 13 (base R); notebook 11 recomputes the exact rates with the score test |
| C1.11 continuous tests of means | Done in notebooks 12 and 04 (base R in notebook 12) |
| C1.3 Lin's adjustment and reduction factor calibration | Done in notebook 14 (base R) |
| C1.3 Bayesian decision rules calibration | Done in notebook 15 (base R) |
| C1.15 Bayesian default lift prior, history split and Monte Carlo standard error | Done in notebooks 18 and 15 (base R); notebook 03 checks the default lift prior |
| C1.13 Lin's adjustment with unequal arms | Done in notebook 17 (base R); notebooks 01, 08 and 14 check the covariate mean's term |
| C8.1 one-sample and paired tests | Done in notebook 21 (base R) |
| C1.16 lift prior from past experiments | Done in notebook 22 (base R) |
| C1.20 posterior draws under prior-data conflict | Done in notebook 22, part D (base R) |
| C1.17 sequential p-values and intervals | Done in notebooks 06 and 09 (base R) |
| B1 ratio metrics | Done in notebook 23 (base R) |
| B2 sequential tests of means and ratio metrics | Done in notebook 24 (base R): regression adjustment in its part E, the Bayesian model for means in its part F |
| C2.1 Dunnett | Done in notebook 26 (base R); notebooks 01, 11, 13, 14, 17 and 25 check Dunnett's level in the engines |
| C2.2 hierarchical testing | Done in notebook 25, part H (base R): the serial gate written out on the primary's score test |
| C2.3 equivalence (TOST) | `TOSTER` |
| C2.4 non-compliance | Done in notebook 27 (base R: two-stage least squares and its HC0 sandwich written out); `AER::ivreg` and `estimatr::iv_robust` remain possible cross-checks |
| C2.5 triggered analysis | Done in notebook 28 (base R: the delta-method estimate, Fieller's quadratic, the chi-square and score tests written out) |
| C2.6 Lee bounds | `leebounds` or hand-written R |
| C2.7 randomization tests | `coin` |
| C2.8 exact anytime-valid 2×2 | `safestats` |
| C2.9 time-to-event | `survival`, `survRM2` |
| C2.10 ordinal outcomes | `ordinal` |
| C2.12 cluster randomization | `clubSandwich` |
| C3.1 regression adjustment | Done in notebook 29 (base R: the interacted regression, HC3, the score's restricted fit and the Mahalanobis check written out); `estimatr::lm_lin` remains a possible cross-check |
| C3.3 AIPW / double ML | `DoubleML` |
| C4.1 difference-in-differences | `did`, `fixest::sunab`, `didimputation`, `bacondecomp`, `HonestDiD` |
| C4.2 synthetic control | `Synth`, `augsynth`, `synthdid` |
| C4.3 structural time series | `CausalImpact` |
| C4.4 regression discontinuity | `rdrobust`, `rddensity` |
| C4.5 general IV | `ivreg`, `ivmodel` |
| C4.6 selection on observables | `DoubleML`, `WeightIt`, `ebal` |
| C5.1 CATE and causal forests | `grf` |
| C5.4 policy learning | `policytree` |
| C6.1 omitted-variable bias | `sensemakr` |
| C6.2 E-values | `EValue` |
| C6.3 Rosenbaum bounds | `rbounds`, `sensitivitymw` |
| C7.1 meta-analysis | `metafor` |

Oracles are run, never read as a source: no code, docs or fixtures from them enter FOE.

## Not covered yet

- `foe.pretest.TrafficForecastingEngine` (Prophet traffic forecast). This could be
  checked against R's `prophet` package, but fitted Prophet models are only loosely
  reproducible across languages.
- The CV-constant (unequal-variance) branch of the continuous sample-size formula has no
  off-the-shelf R equivalent.
- Engines outside the current scope: `foe.srm`, `foe.behavioral` and `foe.forecasting`.
- Helpers in the validated engines that aren't checked yet: non-inferiority, CUPED, aggregate
  φ estimation and bootstrap power.
