# Continuous tests of means: dispersion per arm and heavy tails (roadmap item C1.11)

Status: **implemented 2026-12-15**; decisions in §8, settled during implementation in §9;
the comparisons per challenger on every route (C1.21) in §10, implemented 2026-12-28.

The continuous-metric engine compares means with three kinds of test: the Gamma Wald test on log
means (per transaction, and per visitor as a two-part hurdle), the negative-binomial (NB2)
likelihood-ratio test for count KPIs, and the heuristic route (ANOVA or Welch's ANOVA, with
Games-Howell post-hocs and the monetary z-interval). The C1.3 calibration suite found two defects
on lognormal data with equal means ([design note](../design/calibration-gate.md) §8.4):

1. **One dispersion for all arms.** The Gamma test (both units) and the NB2 test pool one
   dispersion across arms. When the arms' spreads differ the test rejects far too often in one
   direction and far too rarely in the other, and the error does not shrink with the sample.
2. **Heavy tails.** Every route exceeds alpha on heavy tails when the arms differ in size or shape;
   the error shrinks as the sample grows.

This note measures fixes for both. The result: (1) has a fix (a dispersion per arm). (2) has no
fix that uses the sample alone: Bahadur and Savage (1956) show that no test of a mean keeps its
level over all distributions with a finite mean (§3.3), and every in-sample candidate measured (an
Edgeworth correction, a monotone cubic transform, the studentized bootstrap, a skewness flag)
leaves cells far over the band. What works brings in a model of the tail. A lognormal test
(Krishnamoorthy and Mathew 2003), used when a check on the log values does not reject
lognormality, holds alpha on the lognormal cells; a generalized Pareto tail (Taddy, Lopes and
Gardner 2016) does not at these sizes, even when the tail is exactly Pareto (§4.4). Data that are
heavy-tailed and not lognormal keep the limit of (2). The decisions in §8 cover the fix for (1), the
lognormal route and how FOE states what remains.

## 1. Audit

### 1.1 What the engine computes

- **Gamma test of means** (`foe/continuous/gamma_means.py`, `gamma_means_test`; used by the
  Gamma route of `run_comparison_suite` and by the two-part breakdown). Per group g with n_g
  positive values and mean μ_g: one Pearson dispersion for all groups,
  φ = Σ_g Σ_i ((y_gi − μ_g)/μ_g)² / (N − G), and Var(log μ_g) = φ / n_g. Per visitor the hurdle adds
  the conversion share p_g: log mean log(p_g μ_g), variance φ / n_pos,g + (1 − p_g)/(n_g p_g). The
  test is a Wald χ² with G − 1 df on the log means; post-hocs are Bonferroni-adjusted pairs with
  the same pooled φ.
- **NB2 test** (`foe/continuous/negbin.py`, `_run_negbin_lrt`): likelihood ratio between one mean
  and one mean per group, with **one dispersion α shared by all groups** in both models.
- **Heuristic route** (`foe/continuous/paths.py`, `_run_heuristic_path`): the D'Agostino normality
  test and Levene's test pick ANOVA/Tukey (normal and homogeneous) or Welch's ANOVA/Games-Howell
  (otherwise). A code comment says Welch is valid on non-normal data by the central limit theorem.
  The monetary interval (`foe/continuous/monetary.py`) is the Welch z-interval for the difference
  of per-visitor means.

### 1.2 Findings

Lognormal values with mean 1 and shape σ (skewness 1.75 at σ = 0.5, 3.3 at 0.75, 6.2 at 1, 33.5
at 1.5). Per visitor, 5% of visitors buy, so 2,000 visitors at 1:4 leave about 25 buyers in the
smaller arm. Nominal 5%; band 5.62% (4 Monte Carlo standard errors at 20,000 replicates).

- **Shared dispersion, Gamma route.** One challenger, 20,000 replicates:

  | shapes control / challenger | rows control : challenger | shared φ (engine) |
  |---|---|---|
  | 0.75 / 1.5 | 200 : 50 | 30.7% |
  | 0.75 / 1.5 | 200 : 800 | 0.5% |
  | 1.5 / 0.75 | 200 : 800 | 28.2% |
  | 1.5 / 0.75 | 200 : 50 | 1.4% |

  Per visitor (10,000 replicates) the shared-φ hurdle stays at 21.4%, 21.4%, 21.0% for
  0.75 / 1.5 at 10,000 : 2,500, 40,000 : 10,000 and 160,000 : 40,000 visitors: the error does not
  shrink. The pooled φ is a weighted mean of the arms' squared coefficients of variation, so the
  variance of the small heavy arm's mean is understated by a fixed factor at every size.
- **Shared dispersion, NB2.** Mean 3, dispersions 0.5 (control) and 2 (challenger), 1:4:
  16.3% at 200 : 50 and 15.3% at 1,000 : 250; the other way round 1.1% and 1.0%. It does not
  shrink.
- **Heavy tails.** Welch's z on per-visitor values, one challenger, 10,000 replicates, two-sided
  (lower / upper tail):

  | shapes | control visitors, ratio | 2,000 | 10,000 | 40,000 | 160,000 |
  |---|---|---|---|---|---|
  | 0.75 / 1.5 | 1 : 0.25 | 18.2% (18.1/0.1) | 11.2% | 8.1% | 6.3% (5.5/0.8) |
  | 1.5 / 1.5 | 1 : 0.25 | 8.8% | 7.2% | 6.4% | 5.3% |
  | 1.5 / 0.75 | 1 : 4 | 12.2% (0.1/12.0) | 8.3% | 6.1% | 5.8% |
  | 1.0 / 1.0 | 1 : 0.25 | 7.5% | 5.7% | 5.5% | 5.1% |

  The error shrinks roughly as one over the square root of the smaller arm's buyers, and it sits
  in one tail: the direction in which the heavier or smaller arm's mean is underestimated, which is
  the usual draw when its tail is not sampled.

## 2. Hypothesis

A dispersion per arm removes the error that does not shrink. A correction for skewness or a
bootstrap removes enough of the heavy-tail error at these sizes for the grid to pass.

The first part holds (§4.1, §4.2). The second does not (§4.3).

## 3. Methods measured

### 3.1 Dispersion per arm

- **Gamma, per arm.** φ_g = Σ_i ((y_gi − μ_g)/μ_g)² / (n_g − 1), Var(log μ_g) = φ_g / n_g (per
  visitor plus (1 − p_g)/(n_g p_g)). Two references:
  - the χ² with G − 1 df, as now (`chi2_arm`);
  - Welch's form on the log means (`welch_arm`): weights w_g = 1/Var(log μ_g), the statistic and
    the F reference with Welch's λ, with df_g = n_pos,g − 1 per transaction and, per visitor, the
    Satterthwaite df of the two variance terms (the conversion term with n_g − 1). This is the
    statistic of Welch's ANOVA, which the engine already computes, applied to log means with
    their own variances.
- **NB2, per arm.** Welch's z on the counts (the variance of each arm's mean estimated from that
  arm alone). The NB2 likelihood ratio with a dispersion per arm was not measured: under the null
  it needs a joint fit of one mean and G dispersions.

### 3.2 Heavy tails

All four below use the sample alone and were measured on the per-visitor cells with one
challenger.

- **Edgeworth correction.** For the studentized difference T = D / S, D = ȳ₁ − ȳ₀,
  S² = s₀²/n₀ + s₁²/n₁, independent arms, write γ for the skewness of D:
  γ = (κ₃,₁/n₁² − κ₃,₀/n₀²) / σ_D³ with κ₃,g the third central moment of arm g. Expanding
  T ≈ Z(1 − (S² − σ_D²)/(2σ_D²)) with Cov(ȳ_g, s_g²) = κ₃,g / n_g gives the cumulants
  κ₁(T) = −γ/2 and κ₃(T) = −2γ to first order, the same structure as the one-sample studentized
  mean, so P(T ≤ x) = Φ(x) + φ(x) γ(2x² + 1)/6 + O(n⁻¹). Gong et al. (2025, eq. (5)) give the
  same first-order term. The corrected p-value plugs in the sample cumulants.
- **Monotone cubic transform.** h(T) = T + γ/6 + (γ/3)T² + (γ²/27)T³ = ((1 + bT)³ − 1)/(3b) + γ/6
  with b = γ/3. Its first two terms match the Edgeworth term; the cubic makes h increasing
  (h′ = (1 + bT)²), so it inverts in closed form and gives an interval.
- **Studentized bootstrap (bootstrap-t).** 999 resamples per replicate; per visitor the buyer
  count is resampled as Binomial(n_g, k_g/n_g) and the buyers with replacement; equal-tailed
  quantiles of T* = (D* − D)/S*. Measured on 3,000 replicates per cell (runtime).
- **Skewness flag.** Raise a flag when the predicted first-order tail error
  |γ̂| φ(z)(2z² + 1)/6 exceeds ε, and see whether the test holds alpha among unflagged replicates.

### 3.3 Why the sample alone cannot do it

Bahadur and Savage (1956), as stated in Shaikh's lecture notes (Theorem 1.1) and Canay's (lecture
11): let 𝒫 be a class of distributions on ℝ in which (i) every mean exists and is finite, (ii) every
real value is the mean of some member, and (iii) mixtures of members are members. Then any test of
H₀: μ(P) = 0 with size α over 𝒫 has power at most α against every alternative in 𝒫. The
distributions with finite variance, and those with all moments finite, both qualify. The proof
mixes a small weight of a far-away distribution into a null distribution: with probability close
to one the sample contains none of it, so the test cannot tell, while the mean moves anywhere.

This is the per-visitor finding of §4.3 in general form: a sample that has not drawn the tail
cannot reveal it. Romano (2004) extends the result to the t-test, whose size over these classes is
one at every n (Canay, lecture 11; the paper itself is paywalled and not used). Canay gives the
condition that restores uniform validity: a bound on a standardized moment,
E|X − μ|^(2+δ) / σ^(2+δ) ≤ M for some δ > 0 and M < ∞. That is a bound chosen in advance, on the
shape of the tail; FOE serves any industry and does not set one (§8).

What remains is to bring in a model of the tail, which is a different assumption from a bound on it.

### 3.4 Tail models

- **Lognormal values: generalized variable** (Krishnamoorthy and Mathew 2003, §2.1 and §3). With
  log values y of the n positive values of an arm, mean ȳ and variance s², the generalized
  variable for η = log E(X) = μ + σ²/2 is (their eq. (2.5))
  T = ȳ − (Z / (U/√(n − 1))) s/√n + ½ s² / (U²/(n − 1)), Z ~ N(0, 1), U² ~ χ²(n − 1)
  independent. The difference T₁ − T₀ of two arms is the generalized variable for log of the ratio
  of means, and the generalized p-value is estimated from Monte Carlo draws (their Algorithm 1;
  1,000 draws in the screen of §4.4, 10,000 in §4.5). They report coverage equal to nominal for
  n = 3, 10, 20 and log-σ from 0.1 to 10, for one mean. Per visitor, FOE adds log p for the share
  of visitors who buy (k buyers of n visitors, p̂ = k/n), drawn as
  log p̂ − Z′ √((1 − p̂)/(n p̂)) with Z′ ~ N(0, 1) independent of Z and U: the delta method for
  log p̂, whose variance is (1 − p)/(n p). This part is this note's construction, not the paper's
  (the screen of §4.4 drew p from Beta(k + ½, n − k + ½); §4.5 compares the two).
- **More than two arms: an overall test from the same draws** (this note's construction). With
  draws T_g for every arm, the differences D_g = T_g − T_0 against the control form a cloud of M
  points in G − 1 dimensions, centred near the observed differences. With m the mean of the cloud
  and C a covariance of the differences, the generalized p-value is the share of draws at least
  as far from m as the null point 0 in the metric of C: p = #{ (D − m)ᵀC⁻¹(D − m) ≥ mᵀC⁻¹m } / M.
  The draft took C as the cloud's own covariance (as in §4.5); the implementation uses the
  large-sample covariance of the log-means instead (§9, item 8). For two arms this is the
  two-sided region symmetric about the centre; the equal-tailed p-value 2 min(P(D ≤ 0), P(D ≥ 0))
  of the paper stays the two-arm test, and §4.5 compares them.
- **A check for lognormality.** D'Agostino's test (the engine's normality test) on the log values
  of each arm's buyers; the lognormal test is used when no arm rejects at 5%, Welch's test
  otherwise. A route chosen by a test on the same data can change the error rate, so the routed
  test is what is measured.
- **Generalized Pareto tail** (Taddy, Lopes and Gardner 2016, §2, §4). Below a threshold u the
  values are kept as they are; above it the exceedances follow a generalized Pareto distribution
  with shape ξ ∈ (0, 1) and scale σ, whose mean exceedance is λ = σ/(1 − ξ). The mean is
  (Σ_{z<u} z + k(u + λ)) / n with k exceedances. Its variance here follows the structure of their
  eq. (5) with the maximum-likelihood covariance of (ξ, σ) for Var(λ). Two simplifications against
  the paper: the threshold keeps the top 20% of an arm's buyers (at least 10), where the paper
  picks u where σ̂/(ξ̂u) is near one and rising; and the variance is a delta method, where the
  paper uses a Bayesian posterior or its semiparametric bootstrap. The paper works with 50,000 to
  10⁷ observations per group and thresholds in the hundreds or thousands of dollars.

## 4. Evidence

Scripts and results in the scratchpad (`c111/`: `welchlog`, `scale`, `nb`, `skew`, `boot`,
`flag`); they are prototypes, not part of the suite.

### 4.1 Gamma route on the C1.3 grid

Cells over the band (5.62%), with the largest rate, by shape. Per transaction 60 cells, per visitor
45:

| shapes | per transaction: shared / per arm χ² / per arm Welch | per visitor: shared / per arm χ² / per arm Welch |
|---|---|---|
| 0.5 / 0.5 | 4 / 8 / 4 (max 6.6% / 11.2% / 7.1%) | 0 / 0 / 0 |
| 1.0 / 1.0 | 9 / 11 / 11 (10.2% / 18.0% / 12.6%) | 4 / 7 / 7 (6.8% / 8.9% / 8.3%) |
| 1.5 / 1.5 | 12 / 12 / 12 (15.9% / 29.2% / 22.4%) | 8 / 9 / 9 (10.7% / 17.4% / 15.8%) |
| 1.5 / 0.75 | 8 / 12 / 12 (31.0% / 14.6% / 13.7%) | 6 / 9 / 9 (21.3% / 9.8% / 9.6%) |
| 0.75 / 1.5 | 8 / 12 / 12 (47.5% / 39.1% / 31.0%) | 6 / 8 / 8 (28.8% / 21.6% / 19.7%) |
| all | 41 / 55 / 51 | 24 / 33 / 33 |
| smallest rate | 0.5% / 5.1% / 5.0% | 0.7% / 4.8% / 4.8% |

- A dispersion per arm removes the error that does not shrink (unequal shapes: largest rate
  31.0% → 13.7% per transaction, 21.3% → 9.6% per visitor) and the rates far below alpha (smallest
  0.5% → 5.0%, a test that never rejects is not conservative in a useful sense: it has no power).
- It fails more cells than the shared φ, as each small arm's own φ is noisy and heavy-tailed. With
  equal shapes the shared φ is the correct model and pools more data. Welch's df reduces the
  per-transaction excess (55 → 51 cells; 0.5 / 0.5 back to 4) but not per visitor, where the
  conversion term dominates the df.

### 4.2 NB2

Welch's z on the counts against the shared-dispersion LRT, one challenger, 10,000 replicates, all
48 cells of means 0.5 / 3, dispersions (0.5, 0.5), (2, 2), (2, 0.5), (0.5, 2), control 200 and
1,000 rows, ratios 1 : 0.25 / 1 / 4:

- Unequal dispersions: LRT 1.0%–16.3%, not shrinking; Welch 4.8%–7.6%, at most 5.8% at 1,000
  control rows.
- Equal dispersions: LRT 4.7%–5.5%; Welch 4.7%–6.7%, over the band only at 200 : 50 (6.2%–6.7%).

### 4.3 Heavy-tail candidates (per visitor, one challenger)

Two-sided rate, lower / upper tail in brackets; 20,000 replicates except the bootstrap (3,000):

| shapes, visitors, ratio | Welch z | Edgeworth | cubic transform | bootstrap-t |
|---|---|---|---|---|
| 0.75 / 1.5, 2,000, 0.25 | 17.8% (17.7/0.1) | 17.1% (14.3/2.8) | 14.2% (12.9/1.3) | 15.6% (14.5/1.0) |
| 0.75 / 1.5, 10,000, 0.25 | 11.8% (11.6/0.2) | 11.5% (8.5/3.1) | 8.9% (7.1/1.8) | 8.2% (6.8/1.4) |
| 1.5 / 0.75, 2,000, 4 | 12.0% (0.2/11.8) | 11.6% (3.1/8.5) | 8.8% (1.8/7.1) | 9.6% (1.9/7.6) |
| 1.5 / 1.5, 2,000, 0.25 | 8.9% (8.7/0.2) | 17.6% (13.2/4.4) | 14.6% (12.2/2.5) | 15.1% (13.0/2.2) |
| 1.5 / 1.5, 2,000, 1 | 4.2% | 13.8% | 10.7% | not run |
| 1.0 / 1.0, 2,000, 0.25 | 7.5% (6.9/0.6) | 10.3% | 9.0% (6.3/2.7) | 8.5% (6.2/2.3) |
| 0.5 / 0.5, 2,000, 0.25 | 5.8% (4.4/1.4) | 6.2% (3.2/3.0) | 5.8% (3.0/2.8) | 6.1% (3.4/2.8) |

- The corrections move error from one tail to the other, and add error where Welch held alpha
  (equal arms, σ 1.5: 4.2% → 10.7% to 13.8%). The sample skewness of 25 lognormal buyers at σ 1.5 is
  far below the true 33.5 and varies widely; corrections built on it inherit that.
- The bootstrap resamples the same buyers, so it cannot see the unsampled tail either.
- **The skewness flag selects the wrong replicates.** A replicate with small estimated skewness is
  one whose tail was not sampled, which is the replicate that rejects. In the eight unequal-shape
  cells over the band, Welch rejects 23%–98% of the unflagged replicates at ε = 1%, against
  6.7%–17.8% of all replicates; σ 1.5 at 1 : 1 is flagged in 48%–70% of replicates while Welch
  holds alpha there (4.2%–4.3%).
- Gong et al. (2025, Table 1) report the same limit for their Edgeworth-corrected Welch test at
  σ = 1, 5 : 1: the corrected right tail still exceeds its nominal 2.5% by 1.42 points at
  N = 1,500, against their target of 1 point.

At these sizes the data do not carry the information a test of means needs: whether the mean is
far from the bulk depends on draws the sample mostly does not contain (§3.3).

### 4.4 Tail models (per visitor, one challenger)

2,000 replicates per cell (Monte Carlo standard error about 0.5 points; a 2,000-replicate band is
6.95%), so these are a screen, not the gate. Two families of spend per buyer, both with mean 1:
lognormal (as the C1.3 grid) and Lomax, a generalized Pareto from 0 with shape ξ (ξ = 0.4 has a
finite variance and no third moment). Columns: Welch's z; the Pareto tail; the lognormal test on
every replicate; the routed test (lognormal test when the check passes, Welch otherwise); in the
last column the share of replicates where the check passes and where the Pareto fit gives ξ ≥ 0.95
(mean not usable; counted as not rejecting).

| family, shapes, visitors, ratio | Welch | Pareto tail | lognormal test | routed | check passes / ξ ≥ 0.95 |
|---|---|---|---|---|---|
| lognormal 0.75 / 1.5, 2,000, 0.25 | 18.4% (18.3/0.1) | 13.8% | 5.1% (2.5/2.6) | 5.9% (3.5/2.5) | 91% / 14% |
| lognormal 0.75 / 1.5, 10,000, 0.25 | 11.8% | 8.9% | 5.4% | 6.6% (4.2/2.4) | 90% / 5% |
| lognormal 1.5 / 0.75, 2,000, 4 | 11.6% (0.2/11.5) | 9.4% | 4.8% | 5.8% (2.5/3.3) | 89% / 8% |
| lognormal 1.5 / 0.75, 10,000, 4 | 8.7% | 5.0% | 5.8% | 6.6% (2.8/3.7) | 89% / 0% |
| lognormal 1.5 / 1.5, 2,000, 0.25 | 9.3% | 4.1% | 5.0% | 5.2% | 91% / 21% |
| lognormal 1.5 / 1.5, 10,000, 1 | 4.8% | 0.9% | 5.8% | 6.1% | 91% / 0% |
| lognormal 1.0 / 1.0, 2,000, 0.25 | 7.5% | 5.2% | 4.6% | 4.8% | 91% / 5% |
| lognormal, all 30 cells | 4.0%–18.4% | 0.9%–13.8% | 3.7%–6.1% | 4.0%–6.6% | 89%–91% / 0%–21% |
| Lomax 0.2 / 0.4, 2,000, 0.25 | 10.1% (9.9/0.3) | 7.4% | 2.7% | 8.8% (8.5/0.3) | 20% / 8% |
| Lomax 0.2 / 0.4, 10,000, 0.25 | 8.2% | 7.0% | 3.8% (2.8/1.1) | 8.2% | 0% / 3% |
| Lomax 0.4 / 0.2, 2,000, 4 | 7.5% (0.2/7.4) | 6.1% | 3.7% | 7.5% | 0% / 3% |
| Lomax 0.4 / 0.2, 10,000, 4 | 5.9% | 4.2% | 5.4% (0.6/4.8) | 5.9% | 0% / 0% |
| Lomax 0.4 / 0.4, 2,000, 0.25 | 8.1% | 4.6% | 3.1% | 6.3% | 33% / 10% |
| Lomax, all 24 cells | 4.1%–10.1% | 2.4%–7.4% | 2.6%–5.4% | 4.0%–8.8% | 0%–33% / 0%–10% |

- **The lognormal test holds alpha on lognormal data** at every size, with both tails near 2.5%,
  where Welch reaches 18.4%: the model supplies the tail the sample did not draw. Routed through
  the check it reaches 6.6%: the check rejects in about 10% of replicates (two arms at 5%), and
  those are the replicates with an extreme draw, where Welch then errs.
- **On Lomax data the check rejects lognormality** in every replicate at 10,000 visitors and in
  67%–100% at 2,000, so the routed test is mostly Welch and keeps Welch's error (up to 8.8%). The
  lognormal test itself, used regardless, is below alpha in total but lopsided where the shapes
  differ (0.6% / 4.8% at 10,000 : 40,000): it compares lognormal means fitted to data that are not
  lognormal, which differ even where the true means are equal, and that difference becomes
  significant as the sample grows. The check has the power to catch this by then; at 2,000 visitors
  it passes up to a third of Lomax replicates, where the misfit is still small next to the
  sampling error. That trade-off is measured on two families only.
- **The Pareto tail does not hold alpha at these sizes**, even on Lomax data, whose tail is exactly
  generalized Pareto (7.4% at 2,000 : 500), and it is far too conservative where Welch is fine
  (0.9%). With 10 to 25 exceedances the fitted shape is too noisy: in up to 21% of replicates it is
  0.95 or more, where the mean is not usable. The paper's sizes are three to five orders of
  magnitude larger.
- The C1.3 grid is lognormal only. A route that is exact for lognormal data passes it by
  construction; the gate needs non-lognormal heavy-tailed cells (Lomax at least) before it can
  say anything about data that are not lognormal (decision 8).

### 4.5 Overall test and the conversion draw (lognormal data, null)

2,000 replicates per cell, 10,000 draws per arm per replicate (band 6.95%); the generalized test
on every replicate (without the check).

| cells | overall test (ellipse) | equal-tailed (two arms) |
|---|---|---|
| 3 challengers, per transaction, 30 cells (control 50 and 200 rows, 1 : 0.25 / 1 / 4) | 2.7%–5.4% | — |
| 3 challengers, per visitor, 15 cells (2,000 control visitors) | 3.1%–5.3% | — |
| 1 challenger, per transaction, 30 cells | 3.3%–5.4% | 4.1%–5.5% |
| 1 challenger, per visitor, 30 cells (2,000 and 10,000) | 4.4%–6.8% | 4.4%–6.8% |

- The overall test holds alpha in every cell with three challengers. It is conservative where the
  arms are small and the spread is wide (2.7% at 50 : 12 rows, σ 1.5).
- With two arms the ellipse is more conservative than the equal-tailed test where the cloud is
  skewed (σ 1.5, 50 : 12 rows: 3.3% against 4.9%), so the two-arm test stays equal-tailed.
- The highest per-visitor cells (6.2%–6.8% at 10,000 : 40,000) were rerun at 10,000 replicates
  with both conversion draws: 5.0%–5.4%, lower and upper tails 2.5%–2.7% each, identical for the
  normal draw of log p and the Beta draw. The normal draw is used.
- The check on the log values passes in 78%–81% of replicates with four arms (each arm at 5%).

### 4.6 Calibration after the implementation

The C1.3 suite (`tests/calibration/test_continuous_metrics.py`, 20,000 replicates a cell, band
5.62% at a nominal 5%, 2.95% at 2.5%) with the implemented routes, the Lomax cells and the larger
per-visitor cells of §6. A cell fails when its rate is over the band with these draws.

| Cells | Count | Before (C1.3 slice) | After |
|---|---|---|---|
| False positives, light tails (σ 0.5), both routes | 42 | 9 fail, up to 7.2% | 4 fail, up to 7.1% (three challengers of 12 rows) |
| Heuristic route, heavier tails | 84 | 68 fail, up to 40.7%; per visitor up to 29.4% | 11 fail, up to 7.1%; per visitor up to 5.9% |
| Gamma route, equal heavier tails | 42 | 33 fail, up to 15.9% | 39 fail, up to 22.4% |
| Gamma route, unequal tails | 42 | 28 fail, up to 47.5%; down to 0.5% | 41 fail, up to 31.0%; lowest 5.3% |
| Per visitor, 40,000 and 160,000 control visitors, 1 : 0.25 | 8 | not in the grid (shared φ: 22.3% at 40,000) | Gamma 6.9% / 7.3% at 40,000, 5.8% / 5.9% at 160,000; heuristic 5.3%–5.6% |
| Counts, equal dispersions | 12 | all pass, at most 5.4% | 3 fail, up to 6.5% (Welch on counts, 50-row arms) |
| Counts, unequal dispersions | 12 | 7 fail, up to 16.2%; down to 1.1% | 3 fail, up to 7.4%; lowest 4.9% |
| Lomax, heuristic route | 105 | not in the grid | 60 fail, up to 14.0% |
| Lomax, Gamma route | 105 | not in the grid | 92 fail, up to 16.5% |
| Games-Howell intervals | 30 | 16 fail, up to 42.0% | unchanged (computed on every replicate) |
| Monetary interval tails (nominal 2.5%) | 90 | 35 fail, up to 19.0% | unchanged |
| Lognormal interval tails (nominal 2.5%, new) | 60 | — | 1 fails, at most 2.96%; lowest 1.58% |
| Winsorized false positives | 12 | 6 fail, up to 9.7% | all pass, at most 4.69% |
| Winsorized interval tails | 48 | 18 fail, up to 9.9% | unchanged |

327 of the 692 cells fail with these draws. 237 are strict expected failures (`HEAVY_TAILS`,
decision 7): more than 5 Monte Carlo standard errors over the band. 185 cells clearly above
nominal and within 5 standard errors of the band are not strict (`NEAR_TOLERANCE`; 90 of them
fail with these draws). The check runs at the Šidák level of §9, item 11.

- **The error that did not shrink is gone.** The Gamma route no longer rejects far too rarely
  (lowest rate 0.5% → 5.3% with unequal tails) and its rate falls with the sample: per visitor at
  σ 0.75 / 1.5, 1 : 0.25, one challenger, 12.7% (2,000 control visitors) → 9.5% (10,000) → 7.3%
  (40,000) → 5.9% (160,000), where the shared φ stayed at 21%–22%. At the grid's small sizes it
  fails more cells than before, as decision 1 expected: each arm's own φ is noisy and
  heavy-tailed.
- **The heuristic route mostly holds on lognormal data.** The cells that remain over the band are
  the routed test's limit of §4.4: replicates whose check rejects go to Welch's test, and those
  are the replicates with an extreme draw, the case where Welch errs (§4.3). With the check at 5%
  per arm, four arms sent about 20% of replicates to Welch: in the worst cell (σ 0.75 / 1.5,
  50 : 12 rows, three challengers) the lognormal test rejected 2.9% of the replicates it got and
  Welch's test 40% of the 21% it got, 11.4% in all. At the Šidák level (§9, item 11) Welch gets
  9.6% of them and rejects 42%, the lognormal test 3.0% of the rest: 6.7% to 7.1% in all. With
  one challenger: 7.3% to Welch (24% rejected), 6.8% in all. Routing by the check cannot remove
  this part.
- **Lomax data keep the heavy-tail error** on both routes (up to 14.0% and 16.5%): the check
  rejects lognormality in most replicates, and no test of means holds there (§3.3).
- **Counts:** Welch on counts removes the 16% of unequal dispersions; it is slightly over the
  band in 6 of 24 cells (at most 7.4%), five of them with a 50-row challenger, the small-sample
  skew of §4.2.
- **Intervals.** The lognormal interval for the difference of the per-visitor means keeps both
  tails near 2.5% (at most 2.96%, in one non-strict cell). Games-Howell and the monetary
  z-interval are measured on every replicate, as before, though the engine no longer uses
  Games-Howell where the lognormal test runs; `run_business_case` keeps the z-interval unless the
  caller passes `mean_comparisons`. Winsorized data now pass the false-positive cells (at most
  4.69%); their interval tails are those of the unchanged monetary z-interval.
- The module takes about 2 minutes with 8 processes (about 5½ in one; §9, item 9). R notebook 12
  checks the routes in base R, the engine's lognormal test against R's own draws on 12 data sets,
  and nine cells on R's draws.

## 5. Output changes (if §8 is decided as drafted)

- `gamma_means_test` (both units, the two-part breakdown and the post-hocs): a dispersion per
  arm with Welch's reference; the reported `dispersion` becomes one per group. p-values change; no
  field is removed. Whether the field changes type is decision 2.
- NB2 route: the test of means becomes Welch's on the counts; the NB2 fit stays for the reported
  dispersion and the distribution test. The test name in the conclusion changes (decision 4).
- Heuristic route: non-normal data whose log values pass the check get the lognormal test, with
  intervals for the difference and the ratio of means (decision 5); a new test name. Otherwise
  Welch, Games-Howell and the monetary z-interval as now; docs state the limit (decision 7).

## 6. Validation

- Calibration: the shared-dispersion cells of `C1_11` must pass or move to a documented limit set
  (decision 7); per-visitor reference cells at 40,000 and 160,000 control visitors (one challenger,
  σ 1.5, 1:4) show the error shrinking. Runtime of the added cells to be measured (the run above
  took about a minute for 32 cells at 10,000 replicates).
- Lomax cells at both units (decision 8); the routed test on the lognormal cells at 20,000
  replicates.
- R notebook 12 gets the per-arm Gamma test, Welch on counts and the lognormal generalized
  variable in base R; Krishnamoorthy and Mathew's Table 1 limits (their Algorithm 1 column) as
  reference values for one mean.
- **R oracle for the overall test** (decision 5): base R draws the generalized variables of every
  arm with its own random numbers and computes the ellipse p-value (`mahalanobis`, `cov`); FOE's
  p-values on a set of fixed data sets (two to five arms, both units, small and large arms) must
  agree within the Monte Carlo error of the two draws (a tolerance of about 4·√(2p(1 − p)/M)).
  A second check in R: the overall test's rejection rate under the null on a few lognormal cells,
  run in R from R's own draws, within the band of the replicates used.
- Unit tests: per-arm φ against a hand computation; reduction to the shared φ when the arms are
  identical; the NB route against `t.test(var.equal = FALSE)` statistics.

## 7. Sources

- Gong, J., Wang, C., Li, H., Ma, J., Li, H., He, X. (2025). Beyond normality: reliable A/B testing
  with non-Gaussian data. arXiv:2510.23666v1, CC BY 4.0. Eq. (5): first-order Edgeworth term of the
  Welch statistic, used here only to cross-check §3.2; Table 1: residual tail error of the
  corrected test.
- Welch's test and Welch's ANOVA are already in the engine with their sources; the per-arm Gamma
  variance φ_g / n_g is the delta method on each arm's own mean and needs no source beyond §3.1.
- Bahadur, R. R., Savage, L. J. (1956). The nonexistence of certain statistical procedures in
  nonparametric problems. Ann. Math. Statist. 27(4), 1115–1122. No free copy retrieved; tier 2
  through two independent open statements of the theorem: A. M. Shaikh, lecture notes "Pointwise
  vs. uniform consistency in level" (University of Chicago, `home.uchicago.edu/~amshaikh/webfiles/
  uniformity_topics.pdf`, Theorem 1.1 with proof), and I. A. Canay, ECON 481-3 lecture 11
  "Uniformity of the t-test" (Northwestern University), which also states Romano's (2004)
  extension to the t-test and the moment condition of §3.3.
- Krishnamoorthy, K., Mathew, T. (2003). Inferences on the means of lognormal distributions using
  generalized p-values and generalized confidence intervals. J. Statist. Plann. Inference 115,
  103–121. Tier 1: the journal version posted on the first author's university page
  (`userweb.ucs.louisiana.edu/~kxk4695/JSPI-03.pdf`). Eq. (2.5), Algorithm 1, §3 (two means).
- Taddy, M., Lopes, H. F., Gardner, M. (2016). Scalable semiparametric inference for the means of
  heavy-tailed distributions. arXiv:1602.08066v3 (arXiv non-exclusive licence; published in
  Advances in Econometrics 40B, 2019). Tier 1. §2 (model and mean), §4 (semiparametric bootstrap),
  §5 (threshold rule).
- Not used: Zhou, Gao and Hui (1997, Biometrics; two lognormal means), Romano (2004, Scand. J.
  Statist.) and Zhou and Gao (1997, Stat. Med.; Cox's method): no free copy.
- Zhou & Dinh (2004/2005), "Nonparametric confidence intervals for the one- and two-sample
  problems" (UW Biostatistics working paper 233): its abstract reports transformation intervals
  and the bootstrap-t as best on skewed data. The free copy could not be retrieved (HTTP 403), so it
  is not used; the transform of §3.2 is derived here.

## 8. Decisions

Settled while drafting: no bound on the tail set in advance (§3.3; FOE serves any industry), and
no change of estimand on its own (a ratio on the log scale is what the lognormal route of decision 5
compares). Heavy tails that are not lognormal remain an unsolved problem (§3.3); decisions 1 and 7
accept the cells that follow from it.

1. **Dispersion per arm in the Gamma test of means**, both units, with Welch's reference (F with
   Welch's df on the log means), also in the post-hocs and the two-part breakdown. It removes the
   error that does not shrink and the rates near 0%; more grid cells exceed the band than with the
   shared φ (per transaction 51 against 41, per visitor 33 against 24), all with heavy tails or arms
   of 12–50 rows, and they fall under decision 7.
2. **Reported dispersion: one value per group.** `dispersion` becomes a list in group order.
3. **NB2 test of means: Welch's on the counts** (G > 2: Welch's ANOVA; post-hocs Welch pairs,
   Bonferroni as now). The NB2 fit stays for the reported dispersion and the distribution test.
4. **Test names.** The conclusion names the test it ran: "Welch test on counts" for the NB route,
   "lognormal test of means" for decision 5.
5. **Lognormal route.** Where the heuristic route now falls back to Welch on non-normal data, FOE
   checks the log values of each arm's positive values (D'Agostino, 5%); when no arm rejects it
   tests the means with Krishnamoorthy and Mathew's generalized variable (per visitor with the
   conversion share), and reports intervals for the difference and the ratio of means from the
   same draws (replacing the monetary z-interval on that route). The check runs automatically.
   100,000 draws with a fixed seed: the same data give the same answer, and the p-value's Monte
   Carlo error is about 0.0007 at p = 0.05 (about 5 ms of draws per arm).
   - Two arms: the equal-tailed generalized p-value. More than two arms: the overall test of §3.4
     (the ellipse of the differences against the control), not Bonferroni, which is conservative
     and grows linearly with the arms. It is this note's construction, so an R oracle checks it
     (§6). Post-hocs: equal-tailed pairs against the control from the same draws, Bonferroni as
     the other routes.
   - The conversion share per visitor: the normal draw for log p of §3.4 (delta method), for now;
     Tian (2005, Stat. Med.), the generalized-variable treatment of zero-inflated lognormal
     means, stays on the reading list to be checked when a free copy is found.
6. **Pareto tail: not adopted** at these sizes (§4.4).
7. **Heavy tails that are not lognormal: no correction.** The in-sample candidates of §3.2 are not
   adopted (§3.3, §4.3). The C1.3 cells over the band that remain after decisions 1–5 move from
   `C1_11` to a set `HEAVY_TAILS` of strict expected failures, with the reason "no test of means
   holds at this size without a tail model (C1.11 §3.3)", so a change in either direction is
   noticed. The user docs (method page and `docs/risk-flags.md`) state the measured rates.
8. **Calibration cells for other tails.** Lomax spend per buyer (shapes 0.2, 0.3, 0.4, equal and
   unequal) joins the continuous grid at both units, so the gate measures the routed test on data
   that are not lognormal; runtime to be measured.
9. **Sizing from history: a roadmap item of its own** (C1.12). A pre-test option that plans the
   sample size from the tail of historical data (the first-order term of §3.2 gives the size for a
   tail error ε), for when the scale of the tail cannot be estimated from the experiment itself.
10. **Release 3.2.0**, a minor release (p-values of the Gamma and NB routes change, the heuristic
    route gains a test, test names change), ahead of A4b, which moves to 3.3.0.

## 9. Settled during implementation

1. **Where the intervals go.** The lognormal route reports each challenger against the control in
   a new optional field `mean_comparisons` (`MeanComparison`: the model's means, the difference
   and the ratio with equal-tailed intervals at 1 − alpha, not adjusted for the number of
   challengers; the post-hoc rows carry the Bonferroni pairs). `run_business_case` takes these
   rows as an option (`mean_comparisons`, per visitor and two-sided only) and projects from the
   test's own interval instead of the delta-method interval; each row reports `interval_method`.
2. **The NB2 fit on the count route** only supplies `dispersion_alpha`. Its likelihood-ratio test
   against the Poisson is not reported as a distribution test: the route's test of means is
   Welch's ANOVA on the counts (decision 3) and nothing else is claimed from the fit.
3. **Constant values.** An arm whose positive values are all equal has a log-mean with zero
   variance under its own dispersion; the Gamma test of means then fails (`primary_test_failed`)
   instead of borrowing a dispersion from the other arms.
4. **Welch's test with one constant group.** Welch's statistic is defined in the limit where one
   group's variance goes to zero: that group's mean becomes the centre, the other groups give the
   numerator and Welch's λ, and with two groups it is the one-sample t-test of the other group
   against the constant mean. `welch_from_summaries` and `welch_anova` use this limit (a count KPI
   with a variant at zero counts is the common case); with more than one constant group the test
   is undefined and the route falls back as before.
5. **Statistic names.** "F" for the Gamma route and Welch's ANOVA on counts, "D2" for the
   lognormal overall test (also with two arms, where it is the squared standardized distance of
   §9 item 8), "log_ratio" for the lognormal post-hoc pairs, "t" for the Welch pairs.
6. **Adjustment.** `mean_comparisons` is not adjusted (one interval per challenger, as in the
   business case); the post-hocs keep Bonferroni, as on the other routes.
7. **Smallest arm for the check: 8 positive values** (`CHECK_MIN_N`). A minimum of 20 sent the
   small arms of the grid to Welch: 24.2% at 50 : 12 rows and 10.2% at 2,000 : 500 visitors
   (σ 1.5 / 0.75), against 7.6% and 6.2% with a minimum of 8 (D'Agostino's test needs 8); the
   Lomax cells are no worse.
8. **Metric of the overall test.** The draft's metric, the covariance of the cloud of draws, is
   unstable when an arm has 9 or fewer positive values: the term s²/(2U²/(k − 1)) has no fourth
   moment then (it needs k − 1 > 8), so the sample covariance of 100,000 draws varies from seed to
   seed. The R oracle found it: on a data set with an arm of 7 buyers FOE and R gave p = 0.544 and
   0.615 (statistic 0.93 and 0.41). The implementation keeps the cloud's mean as the centre and
   takes C from the large-sample variances of the log-means instead: v_g = s²/k + s⁴/(2(k − 1)) per
   arm (the delta method for μ + σ²/2), plus (1 − p̂)/(n p̂) per visitor, and C = diag(v₁, …,
   v_{G−1}) + v₀ for the differences against the control. Three variants were measured on the null
   cells with three challengers (2,000 replicates): the cloud's covariance, this metric with the
   cloud's mean, and this metric centred on the estimates; all three hold alpha (per visitor
   3.4%–4.9%, per transaction 1.1%–5.2%), and the second is stable across seeds (p moves by at most
   0.009 over five seeds with two arms of 7 values). The two-arm test stays equal-tailed; its "D2"
   statistic is centre²/(v₀ + v₁).
9. **Calibration on arrays.** The suite reproduces the lognormal route without 100,000 draws per
   replicate. With two arms the equal-tailed p-value by Gauss–Legendre quadrature over the
   chi-square quantile of each arm; with more arms Monte Carlo; the interval tails by Monte Carlo.
   Only the decision counts, so each replicate is computed coarsely first (8 nodes, error below
   0.007, or 200 draws per arm) and again at full accuracy (32 nodes, exact to about 10⁻⁵, or
   1,000 draws) where the coarse value is within its error of the threshold (0.02, or 4 Monte
   Carlo standard errors), about one replicate in ten under the null. 1,000 draws instead of 2,000
   moved the rates by at most 0.06 points (Monte Carlo standard error 0.15). The designs are
   computed in parallel processes (`FOE_CALIBRATION_WORKERS`, default up to 8) when most of the
   module runs; each design draws from its own seed, so the results do not depend on it. The
   module went from about 14 minutes to about 2. The routes test checks the reproduction against
   `run_comparison_suite` within the Monte Carlo error of the draws.
10. **Cells added** (decision 8 and §6): Lomax spend per buyer (shapes 0.2, 0.3, 0.4 equal, 0.2 /
    0.4 and 0.4 / 0.2) at both units and both routes, the lognormal intervals' tails per visitor,
    and per-visitor cells at 40,000 and 160,000 control visitors (σ 1.5 / 1.5 and 0.75 / 1.5,
    1 : 0.25). Results in §4.6.
11. **The check's level is adjusted for the number of arms.** Each arm's D'Agostino test runs at
    the Šidák level 1 − 0.95^(1/G): the arms are independent, so on lognormal data some arm
    rejects with probability 5% whatever G. At 5% per arm a rejection grew with the arms (about
    19% with four), and the replicates it sent to Welch's test are those where Welch errs most.
    On the grid (5,000-replicate screen, then the suite): the four-arm cells at σ 0.75 / 1.5,
    1 : 0.25 went from 10.0%–10.1% to 6.0%–6.7% per transaction and from 8.8% to 5.6% per visitor;
    the Lomax cells did not get worse (14.9% → 14.5% at most, per visitor 13.3% → 11.8%).

## 10. Each challenger against the control, on every route

`mean_comparisons` was filled by the lognormal test (§9 item 1) and the delta-method ratio test only.
A metric role in `analyze()` ([metric roles](metric-roles-rope.md)) needs an interval and a p-value per
challenger, so a revenue metric was accepted or refused by the route its data happened to take:
on simulated revenue per visitor (20,000 visitors an arm, 5% buying, 60 data sets a shape) 6 were
refused with lognormal spend and all 60 with Gamma or Lomax spend. With three or more variants
no p-value per challenger was reported, so a secondary metric could never be significant.

**Estimators.** No new test: each row is the route's own test for one pair. Challenger g, control
0, means m, variances of the means v, degrees of freedom d.

| `method` | Test and p-value | Difference | Ratio |
|---|---|---|---|
| "welch" (Welch's ANOVA, counts) | t = (m_g − m_0)/√(v_g + v_0), v = s²/n, Welch–Satterthwaite df | the t interval | Fieller's set with the same critical value |
| "pooled" (standard ANOVA) | the same with v = MSE/n, N − G df | the t interval | Fieller's set with the same critical value |
| "gamma" | Welch's t on the log-means (§3.1) | delta method: a log-mean with variance v gives the mean the variance m²v | exp of the test's interval |
| "lognormal" | the pair's equal-tailed generalized p-value | percentiles of the draws (§9 item 1) | percentiles of the draws |
| "delta" | the Wald z test ([ratio metrics](ratio-metrics.md)) | the Wald interval | Fieller's set |

Sources: Welch's test as in §3.1 and §9 item 4; Fieller's set as in
[relative-lift intervals](relative-lift-intervals.md).

**Consistency.** At R = 1 Fieller's inequality (m_g − R m_0)² ≤ t²(v_g + R² v_0) is the t test's, so a
bounded "welch" or "pooled" ratio interval excludes 1 exactly when the difference interval excludes 0
and p < α. The Welch–Satterthwaite df are those at R = 1 for every R. For "gamma" the ratio interval
agrees with the test; the difference interval can disagree near the threshold. Per transaction
m²v = s²/n, so that interval is Welch's.

**Levels.** Intervals at 1 − α and p-values per challenger, unadjusted, as §9 item 6. The correction
over challengers is the consumer's: Holm over every (metric, challenger) pair in `analyze()`, none
for a guardrail.

**Edge cases.** An unbounded Fieller set is (−∞, ∞) with `relative_interval_unbounded`. A rank test
compares no means and reports no row. A control that is not a variant is refused on every route.

**Calibration** (`tests/calibration/test_mean_comparison_rates.py`, 20,000 replicates a design, about
17 s): Gamma spend per visitor with 10,000 or 40,000 control visitors, normal values with 50 or 200
rows, challengers of 0.25, 1 or 4 times the control, lift 0% and 30%. With equal arms every tail is
within the tolerance of 2.5%. With a challenger of a quarter of the control one tail reaches 3.8% at 10,000
visitors and 3.1% at 40,000: the skewness limit of §3.2, on the smaller arm's side (3 cells strict
expected failures, 10 near the tolerance). Holm over three challengers rejects
wrongly in at most 5.3% of experiments (nominal 5%, within the tolerance of 5.6%).

**R notebook 30**: 1,275 checks in base R (`t.test`, `lm`, `glm`, `uniroot`, `p.adjust`).
