# Means and ratio metrics: sequential tests, regression adjustment and a Bayesian model (roadmap item B2)

Status: **sequential tests of means and ratio metrics implemented 2026-12-24, regression
adjustment (§5) implemented 2026-12-24, the Bayesian model (§6) implemented 2026-12-24**: B2 is
complete; decisions in §12. Settled during implementation of the Bayesian model:

- **Where it's located:** `foe/bayesian/means.py` (per-arm statistics `ArmStats` from values or sums,
  the route rule, the Normal-Inverse-χ² posterior and the weighted draws) behind
  `BayesianEngine.run_mean_analysis` and `run_mean_analysis_from_sums`; the prior
  `NormalInverseGammaPrior` (μ₀, κ₀, ν₀, σ₀²) in `foe/bayesian/priors.py`; `MeanRoute`,
  `BayesianResult.route`, and `route` and `mean_prior` in the settings echo.
- **A ninth sum, `negative_units`:** the hurdle route needs to know that an arm has no negative
  value, which units, positive units, Σy and Σy² do not tell. Per transaction the units are the
  orders with a non-zero value, so units must equal positive plus negative units.
- **The lognormality check from moments:** `foe.stats.goodness_of_fit.dagostino_k2` computes
  D'Agostino's K² from n, the skewness and the kurtosis, with the transforms of
  `scipy.stats.normaltest` (equal to it to 10⁻⁹), so rows and sums go through the same check. The
  logs' central moments come from their raw power sums, which loses digits only when the logs'
  spread is tiny next to their mean. The rule is `foe.continuous.paths.looks_lognormal`'s; a test
  checks that they agree.
- **A prior needs its route:** a `NormalInverseGammaPrior` is on the values' scale or on the
  logs', so it is refused without `route`. A forced route "lognormal" skips the check but still
  needs values of 0 or more and, under the reference prior, 2 positive values that are not all
  equal in every arm.
- **Draws:** each arm's stream is seeded from the call's seed and the SHA-256 of its statistics
  (stream 3, after the conversion engine's 0 to 2). Z is drawn before the χ² variable, so under
  the reference prior per transaction the draws of μ + σ²/2 are those of
  `foe.continuous.lognormal` from the same generator, to 10⁻¹². When no draw has a positive mean
  in every arm (route "normal", means at 0), the lift prior leaves no weight and the call is
  refused (`ValueError`).
- **Rows:** `control_label` is required; the challengers follow in sorted order, and the
  `input_hash` of rows is that of `ContinuousMetricEngine` on the same rows. Per transaction
  every order is an independent unit and the result carries `orders_not_clustered`.
- **Measured** (calibration module `test_bayesian_means`, 4,000 experiments a cell, 20,000 draws,
  about 2 minutes on 4 processes): with the route the engine chooses, each side of P(beat
  control) 2.5%–5.8% on every lognormal cell (both splits, equal and unequal tails), the route
  "lognormal" taken in 93–95% of them; the model on the values forced on the same cells up to
  19.7% on one side (reference rows). Lomax with equal arms at most 5.1%; with a quarter of the
  visitors in the challenger one side 7.0–7.1% (9.7% at 2,000 control visitors with the model
  on the values forced, the one strict expected failure). Reliability with the lift prior the
  world is drawn from: every bin within 2.3 standard errors; reports of 0.95 or more right in
  96–100% of experiments, against 65–95% under the default prior in worlds of small lifts
  (s = 0.02 and 0.05). R notebook 24 part F: 103 checks.

Settled during implementation of the regression adjustment:

- **Where it's located:** `foe/stats/adjusted_mean.py` (`adjusted_means`) computes both arms' slopes,
  adjusted means, variances and covariance from the six sums per arm; `foe.sequential.means`
  takes the three covariate columns (`sum_covariate`, `sum_covariate_sq`, `sum_covariate_cross`)
  as the metric kind "adjusted_mean". Some but not all of them, or them with the denominator
  columns, raise `ValueError`.
- **The covariate mean is that of the pair:** each challenger is compared with the control at
  the covariate mean of the two arms, as §5.1 has it. With several challengers each comparison
  has its own w̄; `run_lin_adjustment` centres on all rows.
- **A covariate constant in an arm** (its centred sum of squares at most 10⁻¹² of the raw one):
  slope 0, so the arm's mean is its plain mean (§8). A covariate constant in both arms gives the
  unadjusted test exactly.
- **Relative lift:** Fieller's interval with the arms' covariance β̂_var β̂_ctrl P (§5.1).
- **Measured** (calibration module `test_sequential_adjusted`, the cells of §7.4 at 10,000
  trajectories a design, about 3.5 minutes on 4 processes): the mSPRT at most 0.8%, the
  group-sequential test 3.7–5.3% with equal arms and up to 10.4% with a 1:4 split (unadjusted
  on the same draws 10.2%), fixed-horizon at the last look up to 8.0%; adjusted and unadjusted
  rates within 0.55 points in every cell; variance at the last look 0.74–1.00 of the unadjusted.
  Slope-change null, group-sequential test with equal arms at k = 0.05: 4.6–5.2% with the
  population term, 6.0–6.3% without (fixed horizon 4.7–5.2% and 6.0–6.2%). Interval
  non-coverage at a 10% lift: always-valid at most 0.4%, repeated 4.4–5.2% (difference and
  relative lift). 20 strict expected failures, all group-sequential with a quarter of the
  visitors in the challenger. R notebook 24 part E: 274 checks.

Settled during implementation of the sequential tests:

- **Where it's located:** the per-arm estimate and variance from the sums in
  `foe/stats/ratio_metric.py` (`ratio_estimates`, B1's estimate over arrays; a mean is the ratio
  with every denominator 1); the closed-form interval in `foe/stats/mixture_sequential.py`
  (`mixture_intervals_plugin`); the engines' code in `foe/sequential/means.py`, behind
  `SequentialEngine.process_mean_trajectory` and `GSDEngine.process_mean_trajectory`. The frame
  helpers moved to `foe/sequential/frames.py` and take any set of cumulative columns.
- **Metric kind from the columns:** the three denominator columns make a ratio, none a mean;
  some but not all raise `ValueError`.
- **Arguments:** `mde` (τ = mde²) for the mSPRT; `num_variants` defaults to the number of
  challengers in the frame and may not be smaller; `max_units` in place of `max_visitors`, echoed
  as `max_visitors`. Two-sample only: a one-sample test of a mean against a fixed value is not
  part of B2.
- **Looks without a variance:** `variance` and the arm's `estimate` are None when not defined
  (fewer than 2 units, no denominator), `observed_diff` 0 when an estimate is missing, LLR and z
  0, and the intervals (−inf, inf).
- **Status and interval agree at ties:** where rounding would put 0 inside the closed-form
  interval of a look that crossed, or outside the interval of one that did not, the half-width is
  moved by one unit in the last place (both tests).
- **Relative lift:** Fieller's interval at c_k with the two arms' variances and no covariance;
  unbounded, (−inf, inf), when the control's estimate is not distinguishable from 0 at c_k.
- **Two group-sequential fixes found on the way:** the first look's boundary used
  Φ⁻¹(1 − spent/sides), which loses digits when a look spends about 10⁻¹⁴ (7.6759 for 7.6761);
  it now uses the upper-tail quantile. And at α = 1, which the repeated p-value's search
  evaluates, the last look could need to spend more than its continuation region holds within
  the integration error; its boundary is then 0 rather than a failed root search.
- **Measured** (calibration modules `test_msprt_means`, `test_gsd_means`, `test_sequential_ratio`,
  10,000 trajectories a design, each about 2 minutes on 4 processes): the rates of §7.1 and §7.3
  within Monte Carlo error. With equal arms and equal tails, the mSPRT at most 2.4% and the
  group-sequential test 3.9–5.4%. Interval non-coverage at a 10% lift 0–2.0% (always-valid) and
  3.5–5.3% (repeated, difference and relative lift); for ratios at a 5% lift 0–1.8% and
  4.0–5.4%. Strict expected failures: 14 mSPRT and 23 group-sequential cells per visitor, all
  with unequal arms or unequal tails, and 21 ratio cells, all on the side of a negative
  difference with a quarter of the buyers in the challenger (§7.3). R notebook 24: 596 checks.

The mixture sequential test (mSPRT, `SequentialEngine`), the group-sequential test (`GSDEngine`)
and the Bayesian engine (`BayesianEngine`) take conversion counts only. Revenue per visitor, items
per visitor and revenue per order can be tested only with the fixed-horizon continuous engine. A team
that watches revenue daily therefore either peeks at a fixed-horizon test or does not look, and a
team that reads results as probabilities has no Bayesian answer for revenue.

This note covers three parts of B2:

- the two sequential tests for a difference in means, with Welch's variance, and for a ratio metric,
  with the delta-method variance of B1 (§3–§4);
- regression adjustment with a pre-period covariate in both sequential tests (§5);
- a Bayesian model for means with a Normal-Inverse-Gamma prior (§6).

For each part it measures false-positive rates on the worlds of the continuous calibration suite
(C1.3, C1.11) and the ratio-metric suite (B1), and sets out the choices for the engines.

## 1. What is missing today

- `SequentialEngine.calculate_llr_vectorized` and `GSDEngine.calculate_gsd_z_score_vectorized` build
  the variance from the conversion rates: p(1 − p)(1/n_var + 1/n_ctrl) with the pooled rate.
- The trajectory models (`SequentialLook`, `GroupSequentialLook`) carry `visitors` and
  `conversions` as required integers.
- The continuous engine (`ContinuousMetricEngine`) analyses once and has no state across looks.
- Lin's adjustment (`run_lin_adjustment`, C1.13) works on rows at a fixed horizon only.
- `BayesianEngine.run_probability_analysis` takes conversions with Beta priors. The monetary
  projection draws order values from a lognormal with a coefficient of variation given by hand,
  not from the data.

## 2. Model

Each arm a has units i = 1, …, n_a (visitors, or buyers for a ratio metric), randomised
independently. Unit i has a value Y_i (revenue to date). For a ratio metric it also has a denominator
X_i (orders to date); for regression adjustment, a pre-period covariate W_i (revenue before the test).

- **Mean per unit.** θ = μ_var − μ_ctrl, with μ_a = E[Y] in arm a. The estimate at a look is
  d = Ȳ_var − Ȳ_ctrl. Welch's variance is V = s²_var/n_var + s²_ctrl/n_ctrl, with s²_a the sample
  variance of the arm's per-unit values.
- **Ratio.** θ = R_var − R_ctrl, with R_a = E[Y]/E[X]. The estimate is d = ΣY_var/ΣX_var −
  ΣY_ctrl/ΣX_ctrl, and each arm's delta-method variance is
  (s²_Y − 2R̂ s_XY + R̂² s²_X) / (n X̄²), from the six sums of B1
  ([ratio-metrics.md](ratio-metrics.md) §2). A mean per unit is the ratio with X_i = 1.
- **Adjusted mean** (§5): the same θ as the mean, estimated with Lin's interacted regression on W.

All three estimates are asymptotically linear: d − θ = (1/n) Σ φ(Z_i) + o(·), with φ the influence
function. The sources in §3 and §5 need this property.

**The variance is not pooled.** Under H₀ the means are equal but the spreads need not be: a price
change can leave mean revenue the same and change its spread. A pooled variance is right only when
the spreads are equal; C1.11 found the same for the fixed-horizon tests.

## 3. The mSPRT with a plug-in variance

### 3.1 Statistic

The engine's mixture log-likelihood ratio (Johari, Pekelis & Walsh, arXiv:1512.04922, eq. (7)) with a
normal mixing distribution of variance τ on θ, at a hypothesised θ₀:

  LLR(θ₀) = ½ [log(V/(V + τ)) + (d − θ₀)² / V · τ/(V + τ)],

with V the plug-in variance of §2, recomputed at every look. The test crosses when LLR(0) ≥
log(m/α) (Bonferroni over m challengers), as for conversions.

### 3.2 Why it holds, and in what sense

Johari et al. (§6.1) prove the mSPRT exactly for normal data with a *known* common variance. For
binary data they plug in the sample rates and note that type I error is then only approximately
controlled, better for small τ. FOE's conversion engine already relies on this, and C1.3 measures it.

For an unknown variance, Waudby-Smith, Arbour, Sinha, Kennedy & Ramdas (2024, arXiv:2103.06476)
give the theory. Their Theorem 2.2, for i.i.d. data with a finite variance and the sample
variance plugged in, gives the asymptotic confidence sequence

  μ̂_t ± σ̂_t √( 2(tρ² + 1) / (t²ρ²) · log( √(tρ² + 1) / α ) )        (their eq. (8))

Corollary 3.4 extends it to any asymptotically linear estimator θ̂_t, with √var(φ) in place of
σ̂_t. Theorem 3.1 covers the average treatment effect in a randomised experiment, with a
(2 + ε)-th moment of the influence function. Proposition 3.5 adds the delta method.

**The set {θ₀ : LLR(θ₀) < log(1/α)} is exactly their interval.** With V = σ²/t and
τ = σ²ρ², (V + τ)/V = 1 + tρ² and 2V(V + τ)/τ = 2σ²(1 + tρ²)/(t²ρ²). So the mSPRT of §3.1 with a
plug-in variance is the confidence sequence of Theorem 2.2 / Corollary 3.4, with ρ² = τ/var(φ).
The guarantee is *asymptotic time-uniform* coverage (their Definition 2.1): it holds as the sample
grows, not at every sample size. One difference: their ρ is a constant, while a fixed τ with a
plug-in variance gives ρ̂_t² = τ/σ̂_t², which converges to τ/σ² almost surely under the same
conditions. The prototype (§7) uses the engine's form.

Lindon, Ham, Tingley & Bojinov (2025, arXiv:2210.08589) write the same boundary as
z² ≤ R^G(g, n, α) = (g + n)/n · log((g + n)/(α²g)) (their eq. (23), with g = nV/τ), and propose an
"asymptotic t" boundary R(g, n, α) that is wider at small n and converges to R^G (Theorem 5.5). The
prototype confirms the identity: the engine's LLR and R^G cross on the same paths in every cell. The
t boundary changes the false-positive rates by at most 0.2 points (§7.2), because the false crossings
come after a few hundred units, where the two boundaries already agree.

What this does not give:

- **A finite-sample guarantee.** Early looks with few buyers rely on the normal approximation
  where it is weakest. The nonasymptotic sequences of Howard et al. (2021, arXiv:1810.08240) need a
  known bound or sub-Gaussian scale, which revenue does not have. That would be a threshold set in
  advance on the data, which FOE does not use.
- **Heavy tails without a (2 + ε)-th moment.** Lomax with shape ξ ≥ 0.5 has no finite variance; the
  grid stops at ξ = 0.4, as the fixed-horizon grid does.

### 3.3 Always-valid p-value and interval

As in C1.17 ([sequential-p-values.md](sequential-p-values.md) §2):

- p_n = min(1, min_{j≤n} exp(−LLR_j(0))), the running minimum;
- the interval at level 1 − α/m is the intersection over looks j ≤ n of
  {θ : LLR_j(θ) < log(m/α)}.

V does not depend on θ₀ here: there are no restricted rates as for conversions. So each look's set
is a closed-form interval,

  d_j ± √( 2V_j(V_j + τ)/τ · log( √((V_j + τ)/V_j) · m/α ) ),

and no root finding is needed. It excludes 0 exactly when LLR_j(0) ≥ log(m/α), so the interval
and the status agree. The empty-intersection rule of C1.17 (report the latest look's own interval)
carries over.

### 3.4 Choice of τ

For conversions, τ = MDE², with the MDE an absolute difference in rate. For a mean, the MDE is an
absolute difference in the metric's unit (say 0.50 in revenue per visitor), and τ = MDE², fixed
before the test (decision 4). A relative MDE times the control mean at each look would make τ depend
on the data, and the validity argument in §3.2 needs τ fixed in advance.

## 4. The group-sequential test with a plug-in variance

### 4.1 Statistic and boundary

Z_k = d_k / √V_k at look k, compared with the error-spending boundary c_k of
[group-sequential-boundaries.md](group-sequential-boundaries.md) §3. The boundary rests on the
canonical joint distribution: under H₀, (Z_1, …, Z_K) is asymptotically multivariate normal with
Cov(Z_j, Z_k) = √(I_j/I_k), with I_k = 1/Var(d_k) (Kim & Tsiatis 2020, eq. (5.3); Lewis 2023,
eq. (8), as checked for C1.8). For a mean, a ratio or an adjusted mean with independent units, d_k
is a sum of independent influence-function terms. The score therefore has independent increments,
and the same form holds asymptotically.

### 4.2 Information

The covariance needs the ratios I_j/I_k. FOE takes them **from the units** (decision 5), as for
conversions: I_k ∝ n_var n_ctrl / (n_var + n_ctrl). This is exact when each arm's per-unit
variance is constant over time and the split between the arms does not change: then
1/Var(d_k) = 1/(σ²_var/n_var + σ²_ctrl/n_ctrl) is proportional to it. It is deterministic,
increases with every new unit, and is the same on every path.

The other way, from the estimate (I_k = 1/V̂_k), is noisy. With heavy tails one large order raises
V̂ and *lowers* the information, so the engine has to skip that look; the boundaries then differ from
path to path (§7.2).

The spending time stays t_k = min(units_k / `max_units`, 1), as for conversions.

### 4.3 Repeated p-value and interval

As in C1.17 §3: the repeated p-value at the stopping or last look, by the same search; the
repeated interval for the difference is d_k ± c_k √V_k at every look. For conversions the interval
inverts the score statistic. Here V does not depend on θ, so the Wald form *is* the inverted
statistic and agrees with the status. The relative lift's interval is Fieller's at c_k, with the
covariance from the same sums (B1 §2, the fixed-horizon form with z replaced by c_k).

## 5. Regression adjustment in the sequential tests

### 5.1 Estimator

Lin's interacted regression, as FOE fits it at a fixed horizon (C1.13,
[lin-unequal-arms.md](lin-unequal-arms.md) §3.3–§3.4), with one pre-period covariate W per unit.
Each arm gets its own slope β̂_a = s_{WY,a} / s²_{W,a}. With the covariate mean w̄ over both arms,

  d = [Ȳ_var − β̂_var (W̄_var − w̄)] − [Ȳ_ctrl − β̂_ctrl (W̄_ctrl − w̄)],

  V = S²_var/n_var + S²_ctrl/n_ctrl + (β̂_var − β̂_ctrl)² s²_W / N,

with S²_a = s²_{Y,a} − 2β̂_a s_{WY,a} + β̂_a² s²_{W,a} the arm's residual variance and N = n_var +
n_ctrl; s²_W here is Σ(W − w̄)²/N over both arms' units, so the last term is
P(β̂_var − β̂_ctrl)² with P = Σ(W − w̄)²/N², the same P as `run_lin_adjustment`. It is the
population term of Ye, Shao, Yi & Zhao (2023, §3.4) that C1.13 added: the variance of the covariate
mean, which the residual variances leave out when the challenger changes the slope. The covariate
mean is shared, so each arm's mean has variance S²_a/n_a + β̂_a² P and the two have covariance
β̂_var β̂_ctrl P; Fieller's interval for the relative lift (§4.3) uses both. Everything comes from per-arm sums: units, ΣY, ΣY², ΣW, ΣW², ΣWY, cumulative
over the units' totals to date. W is fixed per unit, so only the Y sums change between looks.

### 5.2 Why it holds

Lindon et al. (2025) build an asymptotic e-process and confidence sequence for linear-regression
coefficients with heteroskedasticity-robust variances (Theorem 5.4, i.i.d. data with moments of
order above 3 of wε). In a randomised experiment they define the coefficients of the
fully interacted regression as population least squares (Lemma 6.1). The treatment coefficient is
then the average treatment effect, and the residuals satisfy the moment condition by construction
(Lemma 6.2), so Theorem 5.4 applies even when the outcome is not linear in the covariate. Their
§7 reports the asymptotic Gaussian sequence with robust standard errors as one of the sequences
they compare. That sequence is §3's boundary with V from §5.1.

Waudby-Smith et al. (Theorem 3.1) reach the same conclusion for the average treatment effect,
with a working regression that need not be correct. Their proof uses cross-fitting.
Lindon et al.'s Theorem 5.4 needs none for a linear working model with a fixed number of
parameters. FOE follows Lindon et al. here: one covariate, slopes fitted on all units so far.

The group-sequential test uses Z_k = d_k/√V_k with the same boundary (§4). The adjusted estimate is
asymptotically linear, so the canonical joint distribution holds as in §4.1.

### 5.3 Scope

One covariate, for means per unit (decision 9). Several covariates need the cross sums of every
pair, which belongs with B5 (CUPED with several covariates). A covariate for a ratio metric needs
the delta method over three means.

## 6. A Bayesian model for means

### 6.1 Two models

**On the values (route "normal").** Each arm's values are modelled as normal, with the conjugate
Normal-Inverse-χ² prior (Gelman et al., *Bayesian Data Analysis*, 3rd ed., §3.3, eq. (3.6)):
μ | σ² ~ N(μ₀, σ²/κ₀), σ² ~ Inv-χ²(ν₀, σ₀²). The posterior (their eq. (3.7)) has

  μ_n = (κ₀μ₀ + n ȳ)/(κ₀ + n),  κ_n = κ₀ + n,  ν_n = ν₀ + n,
  ν_n σ_n² = ν₀σ₀² + (n − 1)s² + κ₀n/(κ₀ + n) (ȳ − μ₀)²,

and the marginal posterior of the mean is μ | y ~ t_{ν_n}(μ_n, σ_n²/κ_n) (§3.3, unnumbered). The
reference prior p(μ, σ²) ∝ σ⁻² (§3.2) is the limit κ₀ → 0, ν₀ → −1 and gives
μ | y ~ t_{n−1}(ȳ, s²/n) (§3.2, from eqs. (3.3) and (3.5)). Revenue is not normal, but the posterior
of μ under this model is centred on ȳ with scale s/√n, the sampling distribution of ȳ, so for large n
it is calibrated for the mean whatever the shape. For small or skewed samples it inherits Welch's
skew (§7.5).

**A hurdle model on the log values (route "lognormal").** Per visitor, the mean is p · E[X | X > 0].
p, the share of units with a positive value, gets a Beta posterior, as conversions do. The k positive
values' logs get the same Normal-Inverse-χ² model, so the mean of the positive values is
exp(μ + σ²/2), and

  log(mean) = log p + μ + σ²/2.

Under the reference prior, draws of σ² = (k − 1)s²/U² with U² ~ χ²_{k−1}, and μ | σ² ~ N(ȳ, σ²/k),
give exactly the generalized variable of Krishnamoorthy & Mathew (2003, eq. (2.5)) that FOE's
lognormal test of means uses (C1.11, `foe/continuous/lognormal.py`). That route's log-p part is a
normal delta-method draw. The Bayesian route instead draws p from its Beta posterior. So the
Bayesian model on lognormal data is the posterior form of a test FOE already validates, and it
inherits that test's hold on heavy tails: the tail comes from the model, not from the sample alone.

### 6.2 Route choice

The lognormal model's mean exp(μ + σ²/2) is wrong when the log values are not normal: on Lomax data
it converges to the wrong number. So the routes follow C1.11 (decision 10). The hurdle model is used
when every arm's positive values pass the lognormality check on their logs (D'Agostino's K² at the
Šidák level of `foe.continuous.lognormal.check_level`). Otherwise the model on the values is used.
The route is reported.

### 6.3 Priors, lift prior and outputs

- **Arm priors:** the reference prior by default. Optionally a `NormalInverseGammaPrior`
  (μ₀, κ₀, ν₀, σ₀²) on the route's scale, shared by the arms, and the existing `beta_prior` for p on
  the hurdle route (decision 11).
- **Lift prior:** as for conversions (C1.7, C1.16): a prior on the log of each challenger's mean
  over the control's (`DEFAULT_LIFT_PRIOR` N(0, 1), a `LiftPrior` or a `MixtureLiftPrior`), applied
  as importance weights on the draws. On the route "normal", a draw with a mean at or below 0 has
  no log lift and gets weight 0; the effective sample size reports the loss, and below 1,000 the
  existing flag `low_effective_sample_size` is raised.
- **Outputs:** `prob_beat_control`, `prob_being_best`, `expected_uplift` and `expected_loss` (in the
  metric's unit), with their Monte Carlo standard errors, as `BayesianResult` gives for conversions,
  plus `route`.
- **Looks:** the model is fixed-horizon, as the conversion engine is. The plan check (C1.2, C1.19)
  and the peeking flags apply unchanged.

## 7. Evidence

Prototype scripts (not in the repository). Per-visitor revenue: 5% of visitors buy, spend per buyer
lognormal (mean 1, shape σ) or Lomax (mean 1, shape ξ), as in `test_continuous_metrics`. Daily looks
on cumulative sums, null of equal means, α = 0.05 two-sided, one challenger. For the mSPRT,
τ = (r · 0.05)² for r = 0.1 and 0.3, an MDE of 10% or 30% of the control mean. The group-sequential
test uses O'Brien–Fleming-type spending and information from the units. The fixed-horizon reference
is Welch's z at the last look.

### 7.1 False positives, per-visitor means

10,000 experiments a cell (Monte Carlo standard error about 0.2 points at 5%). 240 cells: 10 tail
pairs × 200 / 2,000 / 10,000 control visitors a day × 14 / 56 days × arm splits 1:1 and 1:4 (the
challenger a quarter of the control) × two values of τ. About 4 minutes on 12 processes. The tables
give the largest rate over days and τ.

Equal arms (1:1):

| Tails (control, challenger) | mSPRT 200 / 2,000 / 10,000 a day | GSD | Fixed (Welch) |
|---|---|---|---|
| lognormal 0.5, 0.5 | 1.8 / 2.1 / 1.9% | 5.1 / 5.0 / 5.1% | 5.0 / 5.1 / 5.2% |
| lognormal 1.0, 1.0 | 1.2 / 1.8 / 2.1% | 5.2 / 5.1 / 5.3% | 5.4 / 5.2 / 5.2% |
| lognormal 1.5, 1.5 | 0.4 / 1.6 / 1.7% | 4.4 / 4.8 / 5.2% | 4.8 / 4.9 / 5.3% |
| Lomax, all five pairs | ≤ 2.7% | ≤ 5.8% | ≤ 5.5% |
| lognormal 0.75, 1.5 or 1.5, 0.75 | 7.6 / 6.6 / 4.4% | 10.6 / 7.7 / 6.3% | 8.4 / 6.4 / 5.7% |

Challenger a quarter of the control (1:4):

| Tails | mSPRT | GSD | Fixed |
|---|---|---|---|
| lognormal 0.5, 0.5 | 4.3 / 2.6 / 1.8% | 7.3 / 5.2 / 5.1% | 6.0 / 5.2 / 5.1% |
| lognormal 1.0, 1.0 | 5.7 / 4.5 / 2.4% | 9.5 / 5.9 / 5.2% | 7.0 / 5.5 / 5.2% |
| lognormal 1.5, 1.5 | 5.4 / 6.3 / 4.6% | 10.8 / 7.6 / 6.4% | 8.8 / 6.3 / 5.6% |
| Lomax 0.4, 0.4 | 5.5 / 4.7 / 3.5% | 9.4 / 6.8 / 6.0% | 7.5 / 6.1 / 5.5% |
| heavier tail in the smaller arm (lognormal 0.75, 1.5) | 27.8 / 18.6 / 9.8% | 26.2 / 13.8 / 8.9% | 16.5 / 8.6 / 6.9% |
| heavier tail in the larger arm (lognormal 1.5, 0.75) | 0.8 / 1.8 / 2.0% | 4.7 / 5.1 / 5.3% | 4.9 / 5.3 / 5.2% |

What the tables show:

- **Equal arms hold, except with unequal lognormal tails.** The mSPRT stays at or below 2.7% and
  the group-sequential test at or below 5.8%, in line with the fixed-horizon test.
- **Where the fixed-horizon test fails, the sequential tests fail more.** This happens with unequal
  arms and heavy tails, and above all with the heavier tail in the smaller arm. It is the C1.11
  failure: Welch's statistic is skewed when the arms differ in size and shape, and no test of a mean
  that uses only the sample holds over all such distributions (Bahadur & Savage 1956;
  [continuous-means.md](continuous-means.md) §3.3). Early looks make it worse, because they test at
  the smallest samples, where the skew is largest. The excess shrinks as the daily volume grows.
- **Larger τ (30% MDE) gives the mSPRT more false positives than 10%.** Medians are 1.8% and 0.6%,
  and the largest values in the equal-tail cells are 6.3% and 2.8%. Johari et al. (§6.1) make the
  same remark for binary data.

### 7.2 Remedies tried

- **A minimum number of buyers per arm before the first look** (30 or 100). In the worst cell
  (0.75, 1.5, 1:4, 200 a day, 56 days) a minimum of 100 lowers the mSPRT from 28.5% to 6.0% and the
  group-sequential test from 19.4% to 12.6%. At 10,000 a day it changes nothing (10.6%, 6.6%): the
  small arm has 125 buyers on day 1, and the false crossings still come in the first week. A minimum
  set in advance is also a threshold on the data, which FOE does not use, and it helps only where the
  volume is low.
- **Lindon et al.'s asymptotic t boundary for the mSPRT** (§3.2), 10 cells including the worst: at
  most 0.2 points lower (28.4% to 28.3% in the worst cell).
- **Student's t at Welch's degrees of freedom at each group-sequential look's nominal level.** At
  most 0.1 point of change in 40 cells: the degrees of freedom are in the hundreds after day 1.
- **Information from the estimate (§4.2), 2,000 experiments a cell.** Equal to the units-based
  test with light tails (4.9% against 4.8%). Lower with heavy tails and unequal arms (7.5%
  against 11.4%, fixed 8.6%; 9.0% against 11.2%, fixed 8.3%). The difference comes from looks
  skipped when V̂ jumps: such a path has fewer looks. That is not a property of the boundary,
  and the effect would change with the look schedule.

### 7.3 Ratio metrics (revenue per order, buyers clustered)

B1's worlds: orders per buyer 1 + Poisson(0.2) ("single") or Geometric(0.25) ("heavy"), log order
value 4 + u + e with a buyer effect u ~ N(0, σᵤ) and e ~ N(0, 0.8). Buyers arrive daily; in the
prototype each buyer's orders fall on the day of arrival. 10 / 50 / 200 control buyers a day, 14
and 28 days, τ for a 10% MDE, 2,000 experiments a cell (standard error about 0.5 points).

| Orders, σᵤ, split | mSPRT 10 / 50 / 200 a day | GSD | Fixed |
|---|---|---|---|
| single or heavy, σᵤ 0 or 1, 1:1 | ≤ 1.8% | ≤ 5.6% | ≤ 5.6% |
| heavy, σᵤ 1, 1:4 | 2.7 / 1.2 / 2.2% | 13.6 / 8.2 / 7.0% | 10.0 / 6.6 / 6.0% |
| single, σᵤ 1, 1:4 | 1.2 / 1.6 / 3.2% | 11.5 / 8.6 / 7.2% | 8.8 / 6.4 / 6.3% |
| heavy, σᵤ 0, 1:4 | 9.4 / 3.2 / 2.0% | 10.2 / 6.2 / 5.9% | 7.4 / 5.3 / 5.4% |
| single, σᵤ 0, 1:4 | 3.0 / 2.0 / 2.4% | 10.0 / 6.8 / 6.2% | 7.0 / 5.8 / 5.3% |

The same pattern: equal arms hold. With a 1:4 split and few buyers, the delta-method statistic is
skewed, as Welch's is, and the group-sequential test exceeds the fixed-horizon test's rate. The
calibration module splits the crossings by side (10,000 trajectories a design): nearly all of the
excess is on the side of a negative difference, where the smaller arm's ratio falls short of its
mean while its few buyers have not yet drawn the tail. With a quarter of the buyers, that side
reaches 13.0% (group-sequential) and 7.0% (mSPRT) at 10 buyers a day against α/2 = 2.5%; with
equal arms each side stays at most 2.9%.

### 7.4 Regression adjustment

Each visitor has a value v ~ Gamma(k, 1/k) (mean 1; small k means visitors differ a lot), pre-period
purchases Poisson(λ v) and test purchases Poisson(0.05 v), each purchase lognormal (mean 1, shape σ).
The covariate W is pre-period revenue, Y test revenue. k = 0.05 / 0.2 / 1, λ = 0.1 / 1, σ = 1 / 1.5,
200 and 1,000 control visitors a day, 28 days, splits 1:1 and 1:4, τ for a 10% MDE. 48 cells, 2,000
experiments a cell.

| | Adjusted: mSPRT | GSD | Fixed | Unadjusted: mSPRT | GSD |
|---|---|---|---|---|---|
| 1:1, all 24 cells | ≤ 0.6% | ≤ 5.7% | ≤ 5.5% | ≤ 0.5% | ≤ 5.9% |
| 1:4, all 24 cells | ≤ 0.8% | ≤ 10.8% | ≤ 8.8% | ≤ 0.8% | ≤ 10.8% |

- **The adjustment keeps the tests' rates.** In every cell the adjusted and unadjusted rates differ
  by at most 0.9 points, within Monte Carlo error; with a 1:4 split both carry §7.1's excess.
- **Variance:** at the last look the adjusted V is 0.75–0.99 of the unadjusted one. It is 0.75 when
  the pre-period is long and visitors differ a lot (λ = 1, k = 0.05, σ = 1), and about 1 when the
  covariate says little (k = 1). With 5% buyers, revenue per visitor is mostly zeros, which limits
  what one covariate can explain.
- **The population term is needed.** In a null where the challenger changes the slope but not the
  mean (test purchases Poisson(0.05 v) in the control, Poisson(0.05) in the challenger, k = 0.05),
  dropping the term gives 6.3–6.4% for the group-sequential test and 6.0–6.3% fixed. Keeping it
  gives 4.95–5.3% and 4.85–5.6%. At k = 0.2 the term makes no difference.

### 7.5 The Bayesian model

Reports of P(beat control) ≥ 0.95 ("winner" side) and ≤ 0.05 (the same tail on the loser side) in
null experiments, the default lift prior N(0, 1), 20,000 draws, 2,000 experiments a cell (standard
error about 0.5 points), 2,000 and 20,000 control visitors at the end of the test.

| Tails, split | Model on the values: ≥ 0.95 / ≤ 0.05, 2,000 · 20,000 visitors | Hurdle model on the logs |
|---|---|---|
| lognormal 1.0, 1.0, 1:1 | 3.9 / 4.5% · 4.0 / 5.4% | 5.1 / 4.7% · 5.1 / 4.5% |
| lognormal 1.0, 1.0, 1:4 | 1.5 / 10.1% · 3.3 / 6.9% | 5.1 / 2.8% · 5.0 / 4.5% |
| lognormal 1.5, 1.5, 1:1 | 3.4 / 3.7% · 4.4 / 4.6% | 3.7 / 3.5% · 5.5 / 4.8% |
| lognormal 1.5, 1.5, 1:4 | 0.5 / 10.6% · 2.0 / 8.6% | 3.3 / 2.7% · 4.8 / 5.1% |
| lognormal 0.75, 1.5, 1:1 | 1.1 / 11.7% · 2.9 / 9.7% | 4.0 / 3.6% · 6.1 / 4.2% |
| lognormal 0.75, 1.5, 1:4 | 0.3 / 19.7% · 1.3 / 12.5% | 3.7 / 3.3% · 4.8 / 4.8% |
| Lomax 0.3, 0.3, 1:1 | 4.5 / 4.2% · 4.8 / 4.6% | 2.6 / 3.1% · 4.3 / 3.6% (route not taken, §6.2) |
| Lomax 0.3, 0.3, 1:4 | 1.2 / 9.1% · 3.4 / 6.8% | 1.6 / 2.6% · 4.0 / 2.9% (route not taken, §6.2) |

- **The model on the values has Welch's skew.** With unequal arms or unequal tails, one tail
  reaches 10–20% at a nominal 5%. With equal arms and equal tails it holds (at most 5.4%).
- **The hurdle model holds on lognormal data** in every cell, both tails at most 6.1% (within
  Monte Carlo error of 5%), including the cells where the model on the values reaches 19.7%.
- **Reliability under small true lifts** (1,000 experiments a cell, lognormal 1.0, equal arms,
  true log lifts N(0, s)). With the default lift prior, reports of 0.95 or more are right in 60% of
  experiments (s = 0.02, 5,000 visitors) to 96% (s = 0.05, 50,000 visitors). With a lift prior
  equal to the true spread they are right in 99% (s = 0.05, 50,000 visitors). This is C1.7's
  finding for conversions, and C1.16's remedy carries over.

### 7.6 Worked example

Revenue per visitor, 200,000 visitors an arm at the look, control mean 0.0500 (sd 0.70), challenger
mean 0.0575 (sd 0.72), one challenger, α = 0.05.

- V = 0.70²/200,000 + 0.72²/200,000 = 5.042 × 10⁻⁶, √V = 0.00225, z = 3.34.
- mSPRT with an MDE of 0.005 (τ = 2.5 × 10⁻⁵): LLR(0) = 3.750 ≥ log 20 = 2.996, so the test
  crosses. Always-valid p-value exp(−3.750) = 0.0235; interval (0.00064, 0.01436) at this look.
- Group-sequential, O'Brien–Fleming-type spending, looks at 25% and 50% of the planned units:
  c_1 = 4.333, c_2 = 2.963 (alpha spent 0.0031 by the second look). |z| = 3.34 ≥ 2.963, so the
  test stops; repeated interval 0.0075 ± 2.963 × 0.00225 = (0.00085, 0.01415).

## 8. Edge cases

- **A look with fewer than two units in an arm, or zero variance in both arms** (no buyer yet):
  LLR 0 and z 0, as for an empty arm today. The look is not a crossing and the interval is the
  whole line, reported as (−inf, inf) with the JSON encoding of A3.
- **Zero variance in one arm only:** V comes from the other arm; allowed, as in Welch's test.
- **A ratio with ΣX = 0 in an arm** (no orders yet): no estimate; as above.
- **A covariate with zero variance in an arm:** that arm's slope is 0 and the adjustment reduces to
  the unadjusted mean for it.
- **Cumulative sums that are not cumulative:** units decrease between dates. `ValueError`, as for
  visitors today. Sums of values can decrease (refunds), so they are not checked.
- **Sums of squares over the per-unit totals to date.** For revenue per visitor, a visitor who buys
  on two days contributes (y₁ + y₂)², not y₁² + y₂². A daily table that adds each day's squares
  gives the wrong variance whenever units return. This is a requirement on the input (§9) and on
  the data layer's query, which is a separate item.
- **Information that does not grow** (no new units): the look repeats the previous one, as today.
- **Bayesian, hurdle route with fewer than 8 positive values in an arm:** the lognormality check
  needs 8 (C1.11); the model on the values is used.
- **Bayesian, negative values** (refunds larger than spend): the hurdle route needs positive values
  and is not taken; the model on the values takes any real values.

## 9. Output

- **Sequential input:** cumulative sums per arm and date: `units`, `sum`, `sum_sq`; for a ratio also
  `sum_denominator`, `sum_denominator_sq` and `sum_cross`; for an adjusted mean `sum_covariate`,
  `sum_covariate_sq` and `sum_covariate_cross`. Each is over the units' totals to date, in a frame
  with one row per date and arm, as the conversion engines take. A ratio with a covariate is
  refused (`ValueError`).
- **Sequential engines:** `SequentialEngine.process_mean_trajectory` and
  `GSDEngine.process_mean_trajectory`, reusing the boundary and inference code of C1.17. The existing
  `process_test_trajectory` (conversions) does not change.
- **Sequential models:** `SequentialMeanLook` and `GroupSequentialMeanLook` carry the sums in place
  of `visitors` and `conversions`, plus `variance` (V) and `observed_diff`. The inference fields keep
  their names. Trajectories are new models with the same fields as today's. New schemas go in the
  schema registry (A3); the existing schemas are unchanged.
- **Bayesian:** `BayesianEngine.run_mean_analysis` on rows (a metric column and a variant column,
  with `AnalysisUnit` per visitor or per transaction as `ContinuousMetricConfig` has) and
  `run_mean_analysis_from_sums` (per arm: units, positive units, Σy, Σy² and the first four power
  sums of the positive values' logs, which the lognormality check needs; as implemented also
  negative units, see the status). Both return
  `BayesianResult` with a new optional `route` field.
- **Settings echo:** `tau` and `mde` in the metric's unit, `metric_kind` ("mean", "ratio" or
  "adjusted_mean"); for the Bayesian model `route` and the prior; `input_hash` over the sums or rows.
- **Flags:** `insufficient_variance` when every look so far has zero variance in both arms. The docs
  state the heavy-tail rates of §7.1 and §7.5 (decision 7).
- **`analyze()` and the recommendation** stay with conversions in this item: the facade analyses one
  conversion metric (A4). A continuous primary in `analyze()` is part of A4's own extension.
- **Fragment:** `changes/means-sequential-bayesian.added.md`.

## 10. Validation

- **Unit tests:** the closed-form interval equals the root-found inversion of the LLR. A ratio with
  X = 1 equals the mean. A constant covariate gives the unadjusted test. The mean engine on 0/1
  values gives Welch's variance, not the pooled binomial one, so it differs from
  `process_test_trajectory` (stated in a test). The Bayesian route "normal" with κ₀ = 0, ν₀ = −1
  reproduces t_{n−1}(ȳ, s²/n). The hurdle route's draws of μ + σ²/2 match the lognormal test's
  generalized variable for the same seed stream. Edge cases of §8.
- **Calibration modules** (CI matrix, each about 2 minutes on 4 processes; the largest design,
  2,000 visitors a day for 56 days, takes 3 s for 10,000 trajectories):
  - `test_msprt_means` and `test_gsd_means`: the grid of §7.1 at 10,000 experiments. Gate: false
    positives at most α within 4 standard errors. Cells more than 5 standard errors over the
    tolerance are strict expected failures in `HEAVY_TAILS`, and cells within 5 standard errors
    of it non-strict ones in `NEAR_TOLERANCE`, as in C1.11. Coverage of the always-valid and
    repeated intervals (difference and relative lift) at a 10% lift, simultaneous over looks, on
    the equal-tail cells with equal arms at 200 and 2,000 visitors a day. Reference rows: each side
    of the false crossings, Welch's fixed-horizon z checked at every look, and Pocock-type
    spending.
  - `test_sequential_ratio`: the cells of §7.3 with B1's tail check per side (each side at most
    α/2), for both tests, and the three intervals at a 5% lift.
  - Each module checks that its bulk simulation scores trajectories as the engine does.
  - `test_sequential_adjusted`: the cells of §7.4 and the slope-change null (k = 0.05 and 0.2,
    both splits, both volumes), 10,000 trajectories a design; interval coverage at a 10% lift
    on the equal-arm cells with σ = 1. Reference rows: the unadjusted tests and the tests
    without the population term on the same draws, Lin's fixed-horizon z at the last look, and
    the variance ratio.
  - `test_bayesian_means`: each tail of §7.5 at most 5% within 4 standard errors, per route on the
    data the route is taken for; the model on the values with unequal arms as strict expected
    failures. Reliability with the lift prior the world is drawn from (gate, as C1.7), and with the
    default prior as reference rows.
- **R oracle**, notebook 24 (base R): Welch's variance from R's per-visitor values, the delta
  variance from a cluster-robust `lm`, the mixture LLR by numerical integration and its inversion
  by `uniroot` intersected over the looks, the first group-sequential boundary from the spending
  function, the repeated intervals with Fieller's by `polyroot`, and decisions on R's own null
  trajectories (596 checks); in part E the adjusted estimate against `lm(y ~ arm * I(w − w̄))`,
  its variance with the population term from per-arm `lm` fits, and Fieller's interval with the
  arms' covariance (274 checks). In part F the posterior parameters of §6.1 against the formulas
  written out independently, D'Agostino's K² from the paper's formulas and the route rule, and
  P(beat control) by numerical integration of the two t densities (route "normal") or from R's
  own draws of the hurdle model, with a flat and the default lift prior (103 checks). The later group-sequential boundaries have their oracle in notebook 09 (C1.8).

## 11. Sources

- **Waudby-Smith, Arbour, Sinha, Kennedy & Ramdas (2024)**, *Time-uniform central limit theory and
  asymptotic confidence sequences*, Annals of Statistics; arXiv:2103.06476 v9. Tier 1, open. Used:
  Definition 2.1 (asymptotic confidence sequence), Theorem 2.2 and eq. (8) (Gaussian mixture with a
  plug-in variance), Corollary 3.4 and eq. (30) (asymptotically linear estimators), Theorem 3.1
  (randomised experiments, (2 + ε)-th moment), Proposition 3.5 (delta method), Proposition 2.9
  (delayed start, considered in §7.2).
- **Lindon, Ham, Tingley & Bojinov (2025)**, *Anytime-valid inference in linear models and
  regression-adjusted causal inference*, arXiv:2210.08589 v5. Tier 1, open. Used: Theorem 5.4
  (heteroskedasticity-robust asymptotic e-process), eq. (23) and Theorem 5.5 (Gaussian and
  asymptotic t boundaries), Lemmas 6.1 and 6.2 (the fully interacted regression in a randomised
  experiment), §7 (robust standard errors in the sequences).
- **Johari, Pekelis & Walsh**, *Always valid inference: bringing sequential analysis to A/B
  testing*, arXiv:1512.04922 v3. Tier 1, open. Used: eq. (7) (mixture likelihood ratio), §6.1 (two
  streams: exact for normal data with a known variance; plug-in for binary data and its caveat on
  τ).
- **Gelman, Carlin, Stern, Dunson, Vehtari & Rubin (2013)**, *Bayesian data analysis*, 3rd ed.,
  free edition on the authors' page. Tier 1. Used: §3.2, eqs. (3.3) and (3.5) and the marginal
  t_{n−1}(ȳ, s²/n) (reference prior); §3.3, eqs. (3.6) and (3.7) and the marginal
  t_{ν_n}(μ_n, σ_n²/κ_n) (conjugate prior).
- **Howard, Ramdas, McAuliffe & Sekhon (2021)**, *Time-uniform, nonparametric, nonasymptotic
  confidence sequences*, arXiv:1810.08240. Tier 1, open. Used only to note that nonasymptotic
  sequences need a known bound or scale (§3.2).
- **Kim & Tsiatis (2020)** and **Lewis (2023)**: the canonical joint distribution and error
  spending, as checked for C1.8 ([group-sequential-boundaries.md](group-sequential-boundaries.md)
  §8).
- **Ye, Shao, Yi & Zhao (2023)**: the population term of the interacted estimator, as checked for
  C1.13.
- **Krishnamoorthy & Mathew (2003)**: the generalized variable for a lognormal mean, as checked for
  C1.11.
- **Deng, Knoblich & Lu (2018)**: the delta-method variance of a ratio, as checked for B1.
- **Bahadur & Savage (1956)**: no test of a mean holds uniformly over distributions with heavy
  tails, as used in C1.11.

## 12. Decisions

Each decision states what was chosen and why, then the alternative.

1. **Scope: all of B2 in one item**: the sequential tests for means and ratio metrics, regression
   adjustment in them, and the Bayesian model for means. The three parts share the sums, the
   heavy-tail limits and the release. Alternative: the sequential tests alone, with regression
   adjustment in stage 5 and the Bayesian model as a separate item.
2. **Variance: Welch's plug-in, per arm.** It is valid when the spreads differ under H₀ (§2), and it
   is the variance of the sources' influence function. Alternative: the pooled variance, exact only
   with equal spreads, and it would make revenue tests differ from C1.11's fixed-horizon routes.
3. **Input: cumulative sums per arm and date** (§9), so the engines stay stateless and the data layer
   can compute them in SQL. Alternatives:
   - row-level data per unit and date: the engine computes the sums, but the frames grow with
     units × dates;
   - running state (A6): deferred to A6, which will cover every sequential engine.
4. **τ from an absolute MDE in the metric's unit**, fixed before the test (§3.4). Alternative: a
   relative MDE times the control mean at the *first* look, which is still fixed once set, but
   depends on early data and would need its own validity argument.
5. **Group-sequential information from the units** (§4.2): exact with constant spreads and split,
   deterministic, and the same as for conversions. Alternative: from the estimate, 1/V̂ (§7.2),
   lower rates with heavy tails because it skips looks, path-dependent boundaries, and a slower
   calibration.
6. **Intervals and p-values as in C1.17:** running-minimum always-valid p-value with the intersected
   closed-form interval for the mSPRT, and the repeated p-value with the Wald interval at c_k
   (difference) and Fieller's (relative lift) for the group-sequential test. Alternative: p-values
   only.
7. **Heavy tails with unequal arms: no fix; strict expected failures and stated rates**, as in C1.11
   (§7.1, §7.2). A minimum sample is a threshold set in advance and helps only at low volume, and the
   t reference and the t boundary change nothing. The docs state the rates by split and tail, and
   recommend equal splits for revenue tests. Alternatives:
   - a minimum number of units per arm before the first look, set by the user (no default);
   - a new flag `unequal_arms_heavy_tails` when the split is not 1:1 and the sample kurtosis of the
     smaller arm is above that of the larger. C1.11 found no data-driven screen that separates the
     cells that fail.
8. **Release:** an `added` fragment in the stage-4 release; new models and schemas, nothing renamed;
   `analyze()` unchanged (§9). Alternative: wait to release until A4 takes continuous metrics.
9. **Regression adjustment: Lin's interacted estimator with the population term, one covariate, for
   means per unit** (§5). It is C1.13's estimator and the source's model (Lindon et al., Lemma
   6.1), and the population term is needed when slopes differ (§7.4). Alternatives:
   - CUPED's single pooled slope, θ = Cov(W, Y)/Var(W) over both arms: simpler, but with a
     challenger that changes the slope its variance needs the same correction, and it differs from
     FOE's fixed-horizon adjustment;
   - several covariates now, with all cross sums in the input: belongs with B5;
   - a covariate for ratio metrics too.
10. **Bayesian routes as in C1.11** (§6.2): the hurdle model on the logs when every arm's positive
    values pass the lognormality check, the model on the values otherwise, with the route reported.
    On lognormal data the hurdle model holds where the model on the values reaches 19.7% (§7.5),
    and the route rule is the one FOE's fixed-horizon test already uses. Alternatives:
    - the model on the values only: what the roadmap entry names, but it inherits Welch's skew with
      unequal arms;
    - the hurdle model only: its mean is wrong on data that are not lognormal.
11. **Bayesian priors** (§6.3): the reference prior per arm by default, an optional
    `NormalInverseGammaPrior` shared by the arms, the existing `beta_prior` for the share of buyers,
    and the existing lift priors on the log of the mean ratio. A shared informative prior favours
    the smaller arm, as a shared Beta prior does (C1.15); the docs say so, and a history split
    between arms (as `history=` does for conversions) is left to a later item. Alternatives:
    - no lift prior for means: the reported probabilities then rest on the arm priors alone, and
      C1.7's reliability gap has no remedy;
    - a history split now, which needs past experiments' sums in the input.
12. **Bayesian placement and validation** (§9, §10): `run_mean_analysis` on rows and
    `run_mean_analysis_from_sums` in `BayesianEngine`, returning `BayesianResult` with `route`; the
    calibration module `test_bayesian_means` gates both tails per route and reliability under the
    lift prior the world is drawn from. Alternative: a separate engine class for means.
