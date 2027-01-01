# Lin's adjustment: unequal arms and the population effect (roadmap item C1.13)

Status: **implemented 2026-12-16**; decisions in §9. Settled during implementation:

- **No conversions in either arm.** The note's first draft said `ci` is then (−1, 1). It is not:
  away from 0 the restricted fit has rates inside (0, 1), so the limits are finite and symmetric,
  as Laud's interval is for 0/n against 0/n (§4).
- **Where the code lives.** `foe.stats.regression_score` (`binary_arm`, `lin_score_z`, the two
  interval functions, rows grouped by distinct (x, y) per arm); `compute_lin_score_intervals` in
  `foe.frequentist.confidence`; the route in `run_lin_adjustment`.
- **Runtime** (§5.5): with 1,000,000 rows and three challengers, 1.6 s instead of 1.0 s with a
  whole-number covariate, 4.3 s instead of 1.1 s with a continuous one.
- **Calibration and R** (§5.4, §7): every binary and heterogeneous-slope cell lost its expected
  failure; R notebook 17 rebuilds the statistic from its definition.

`run_lin_adjustment` fits the interacted regression of Lin (2013) and tests each challenger with an
HC3 z-statistic. The calibration suite ([design note](../design/calibration-gate.md) §9.5) found
two defects:

1. **Unequal arms.** On binary outcomes the HC3 z-test and its intervals are skewed against the
   smaller arm. At a nominal 5% it rejects up to 19.6% with 0.5 expected conversions in the smaller
   arm, and 23.1% family-wise with three challengers. The fixed-horizon test had the same defect
   (C1.10), but its fix, the skewness-corrected score test, needs counts and has no regression form.
2. **Population effect.** When the challenger changes the covariate's slope, the sandwich variance
   leaves out the variance of the covariate mean. Each tail of `ci` then misses 3.2–4.1% at a
   nominal 2.5%, and the error does not shrink with n.

This note fixes both. For binary outcomes, the test and both intervals use a skewness-corrected
score statistic built from the regression. It reduces to C1.9's test when the covariate is
constant. Every outcome gets the variance term of the covariate mean (Ye et al. 2023).

## 1. Audit

### 1.1 What the engine computes

Per arm a (control 0, challenger 1), with x̄ the covariate mean over all N rows, x̄ₐ and ȳₐ the
arm's means, Sₐ = Σ(xᵢ − x̄ₐ)², and bₐ the arm's least-squares slope:

- fitted mean at x̄: mₐ = ȳₐ + bₐ(x̄ − x̄ₐ);
- weights cᵢ = 1/nₐ + (x̄ − x̄ₐ)(xᵢ − x̄ₐ)/Sₐ, so mₐ = Σ cᵢ yᵢ; leverages hᵢ = 1/nₐ + (xᵢ − x̄ₐ)²/Sₐ;
- HC3 variance Vₐ = Σ cᵢ² eᵢ²/(1 − hᵢ)² with eᵢ the arm's residuals;
- z = (m₁ − m₀)/√(V₁ + V₀), Šidák-adjusted α; `ci` is the Wald interval; `ci_relative` is
  Fieller's interval for m₁/m₀ with the same variances.

The calibration arrays reproduce the engine to a relative 10⁻¹² (calibration note §9.1).

### 1.2 Why the score test of C1.10 does not carry over as it is

C1.10's statistic gets its accuracy from the binomial link between mean and variance: under the
null it evaluates the variance at the restricted rates, not at the observed ones. A sandwich has
no such link. The prototype tried the regression analogue that keeps the sandwich: the HC variance
from the residuals of the restricted least-squares fit. It changes almost nothing (0.5 expected
conversions: 19.1% against the Wald test's 19.1% one-sided; 12.5 expected: 7.3% against 7.3%).
The restricted residuals add only the square of the restriction's shift to each arm's variance,
which is second order. A skewness correction on that variance makes moderate cells worse
(12.0% → 12.7% at 2.5 expected conversions). Laud's correction assumes a variance fixed under the
null, which a sandwich is not.

## 2. Hypothesis

The effect is the difference of the population means, θ = E Y⁽¹⁾ − E Y⁽⁰⁾ (calibration note,
decision 20), estimated by m₁ − m₀; the ratio is E Y⁽¹⁾ / E Y⁽⁰⁾, estimated by m₁/m₀. A challenger
is tested against H₀: θ = θ₀ (θ₀ = 0 for the test), or for the ratio, E Y⁽¹⁾ − R E Y⁽⁰⁾ = 0.

## 3. Method

### 3.1 Restricted fit

Per arm, write the fit in the parameters (mₐ, bₐ) for the regressors (1, x − x̄). The inverse of
the arm's cross-product matrix has entries A₀₀ = 1/nₐ + dₐ²/Sₐ and A₀₁ = −dₐ/Sₐ, with
dₐ = x̄ₐ − x̄. The least-squares fit under the linear restriction m₁ − R m₀ = θ₀ moves both arms
along their first column of A:

    D = m₁ − R m₀ − θ₀,   λ = D / (A₀₀⁽¹⁾ + R² A₀₀⁽⁰⁾),
    m̃₁ = m₁ − A₀₀⁽¹⁾ λ,   b̃₁ = b₁ − A₀₁⁽¹⁾ λ,
    m̃₀ = m₀ + R A₀₀⁽⁰⁾ λ, b̃₀ = b₀ + R A₀₁⁽⁰⁾ λ.

(R = 1 for the difference, θ₀ = 0 for the ratio.) This is closed form; there is no iteration. With
a constant covariate and θ₀ = 0 the restricted fitted value is the pooled rate, the restricted
estimate of C1.9's test.

### 3.2 Binary outcomes: skewness-corrected score

*Changed by C3.1b (2027-01-01): V below took fitted values outside [0, 1] as 0 or 1, which
overstates the variance with skewed covariates. The variance and third moment per arm are now those of
[regression-adjustment.md §5.5](regression-adjustment.md#residual-variance); the restricted fit and
eq. (3) are as here.*

When every outcome value is 0 or 1, the restricted fitted value of row i is
μ̃ᵢ = m̃ₐ + b̃ₐ(xᵢ − x̄), clipped to [0, 1]. Its binomial variance and third central moment give

    V = N/(N − 1) · [Σ₁ cᵢ² μ̃ᵢ(1 − μ̃ᵢ) + R² Σ₀ cᵢ² μ̃ᵢ(1 − μ̃ᵢ)] + P,
    μ₃ = Σ₁ cᵢ³ μ̃ᵢ(1 − μ̃ᵢ)(1 − 2μ̃ᵢ) − R³ Σ₀ cᵢ³ μ̃ᵢ(1 − μ̃ᵢ)(1 − 2μ̃ᵢ),

with P the population term of §3.4. Both follow from mₐ = Σ cᵢ yᵢ with independent rows. The
statistic is Laud's (2017) eq. (3), as in C1.9 (`foe.stats.score.corrected_score`): Z solves
D − μ₃/(6V)·(Z² − 1) = Z√V.

- With a constant covariate (cᵢ = 1/nₐ) and θ₀ = 0, Z is C1.9's `two_sample_score_z` exactly
  (the prototype matches it to rounding, apart from the N/(N − 1) factor; decision 3).
- `ci` is the set of θ₀ with |Z(θ₀)| ≤ z (one-sided: one inequality). Its limits are found by root
  search, as in C1.10. `ci_relative` is the set of R with |Z| ≤ z for H₀: E Y⁽¹⁾ − R E Y⁽⁰⁾ = 0.
  The p-value is the normal tail of Z(0), so the test and `ci` agree by construction.
- The restricted LS fit is not the restricted maximum likelihood fit that C1.10 uses (Laud,
  Appendix A.1). The two agree at θ₀ = 0 with a constant covariate. Away from 0 they differ, so
  with a constant covariate the intervals are close to C1.10's but not identical (decision 2).

The binomial variance is evaluated at the linear fit. If E[y | x] is not linear in x, μ̃ᵢ is off by
the misspecification, to first order. The prototype measured a step-shaped conversion curve
(§5.1): the rates did not change.

### 3.3 Other outcomes

Continuous outcomes keep the HC3 Wald test and Fieller's interval, plus the term P of §3.4. Two
measured reasons:

- The Edgeworth correction of the studentized statistic (the cubic transform of the C1.11 note,
  §3.2) fixes binary cells at moderate counts, but fails at small ones: 36.7% at 0.5 expected
  conversions, 17.1% at 2 with equal arms. A general outcome gives no way to tell small counts
  from large skew.
- On heavy tails every test of means fails at these sizes (C1.11 note §3.3). The lognormal cells
  stay in `HEAVY_TAILS`.

### 3.4 Population term

Ye, Shao, Yi and Zhao (2023, §3.4) estimate the variance of the contrast θ̂ₜ − θ̂ₛ of the
interacted (ANHECOVA) estimator by

    SE²ₜₛ = π⁻¹ₜ S²ₜ(β̂ₜ) + π⁻¹ₛ S²ₛ(β̂ₛ) + (β̂ₜ − β̂ₛ)ᵀ Σ̂ₓ (β̂ₜ − β̂ₛ)

(on the √n scale; the full matrix is eq. (19), estimating V_SR(ℬ) of Theorem 2, eq. (16)). The
target is θ = E Y⁽ᵗ⁾ under i.i.d. sampling (their condition (C1)), the effect in the population.
They write that heteroskedasticity-robust formulas "cannot be directly applied here, because they
do not account for the additional variation introduced by centering the covariate". The first two
terms are the per-arm residual variances, which FOE keeps in HC3 form (continuous) or replaces by
§3.2's binomial variance (binary). The third is the term C1.13 adds, divided by N:

    P = (b₁ − R b₀)² · Σᵢ (xᵢ − x̄)² / N²,

over all rows, with the restricted slopes in §3.2 and the unrestricted ones in the Wald route.
For Fieller's interval the term enters the arm variances and their covariance:
Var(m₁) += b₁² s, Var(m₀) += b₀² s, Cov(m₁, m₀) += b₁ b₀ s, with s = Σ(xᵢ − x̄)²/N². With a
lift that scales the outcome, b₁ ≈ R b₀ at the true ratio, so P is nearly 0 for `ci_relative`
there. The third central moment of the covariate mean is left out of μ₃; it is of order N⁻² as
the other terms are, but it has a factor (b₁ − R b₀)³, small wherever P is.

With three challengers each comparison has its own P. Lin's Theorem 2 (the sample effect under
the Neyman model) is not contradicted: there the covariate mean is fixed, and the sandwich is
conservative.

## 4. Edge cases

- **No conversions, or all rows converted, in both arms** (binary): at θ₀ = 0, V = 0, Z = 0 and
  p = 1. Away from 0 the restricted fit has rates inside (0, 1), so `ci` is finite and symmetric,
  as Laud's interval is for 0/n against 0/n. A limit that is not crossed is the end of the range,
  −1 or 1.
- **μ̃ outside [0, 1]**: clipped in μ₃ only since C3.1b (before, in V too). With a strong covariate the linear fit can leave
  [0, 1] at extreme x.
- **Covariate constant within an arm** (Sₐ = 0): bₐ = 0 and cᵢ = 1/nₐ, as now.
- **Rows fit exactly** (leverage 1): continuous outcomes keep the current nan rule. The binary
  route does not use leverages, but an arm that is fit exactly has 2 rows; it gets nan as well,
  for one rule across outcomes (decision 7).
- **Undefined ratio**: control fitted mean 0 → `relative_lift` None and `ci_relative` None, as
  now.
- **Grouped rows**: cᵢ depends only on xᵢ, so the binary sums run over distinct (x, y) pairs per
  arm; the root search then costs the number of distinct pairs, not rows.

## 5. Evidence

Prototype in the scratchpad (`c113/proto.py`; its HC3 arrays match the calibration module's to
10⁻¹⁵). The grid is the calibration grid (§9.6 of the calibration note): base rate 1, 5 and 20%;
200, 1,000 and 5,000 control rows; challenger : control 1 : 4, 1 : 1 and 4 : 1; 20,000 replicates
per cell. Tolerance one-sided 5.62%, a tail 2.94%.

### 5.1 False positives, binary, worst one-sided rate per candidate

| Candidate | 1 challenger | 3 challengers | Step-shaped curve |
|---|---|---|---|
| HC3 Wald (now) | 19.5% | 23.2% | 19.6% |
| HC3 on restricted residuals | 19.1% | not run | not run |
| Edgeworth, cubic transform | 37.1% | 30.7% | 37.3% |
| Binomial variance at restricted fit | 5.9% | 6.4% | 5.6% |
| **Same, skewness-corrected (§3.2)** | **5.6%** | **5.4%** | **5.5%** |

With the population term P included, the worst rate of §3.2 over all 162 binary null cells (1 and
3 challengers, three alternatives) is 5.61%. The step-shaped curve has conversion probability 0.2,
1 or 3 times a constant at 0, 1–3 and 4+ sessions, scaled to the base rate. Equal arms stay at
most 5.3%, as now.

### 5.2 Interval tails, binary, lift 10% and 30%

Worst tail over `ci` and `ci_relative`, 108 cells: HC3 Wald and Fieller (now) 17.4%; cubic
transform 45.4%; binomial variance 3.5%; **§3.2 2.90%**. The tails of §3.2 are 0.0–2.9%. The
lowest are at 0.5 expected conversions, where the interval is wide.

### 5.3 Heterogeneous slopes, normal outcome, equal means

Each tail of `ci` against the population effect 0, slope 0 or 1.4 against 0.7:

| | 200 control rows | 1,000 control rows |
|---|---|---|
| HC3 (now) | 3.3–4.1% | 3.2–4.0% |
| HC3 + P | 2.3–2.6% | 2.3–2.8% |
| HC3 + P, equal slopes | 2.4–2.7% | 2.4–2.6% |

### 5.4 Calibration module

The engine's route in the calibration module (same grid, 20,000 replicates; calibration note
§9.7): binary false positives at most 5.3% (162 cells, one and three challengers; before up to
23.1%); `ci` and `ci_relative` tails at most 3.1%, with 4 of 216 binary tails over the band, all
within 5 MC standard errors (the upper tail at a 30% lift, 1 : 4, about 3 expected conversions in
the challenger); heterogeneous slopes 2.3–2.7%. Lognormal cells with unequal arms still fail
(`HEAVY_TAILS`, up to 7.7%); with equal arms they pass. On a second seed no unmarked cell fails.

### 5.5 Runtime

`run_lin_adjustment`, three challengers, 5% conversion:

| Rows | Whole-number covariate (sessions) | Continuous covariate |
|---|---|---|
| 10,000 | 0.02 s (other outcomes 0.01 s) | 0.03 s (0.01 s) |
| 100,000 | 0.13 s (0.08 s) | 0.24 s (0.08 s) |
| 1,000,000 | 1.6 s (1.0 s) | 4.3 s (1.1 s) |

The restricted fit by quasi-likelihood (decision 2's alternative) measured 8–15 times slower per
interval search than least squares in the prototype, for limits that agreed to about 0.1% of the
rate at 125,000 rows and more.

## 6. Output changes

- Binary outcomes: `p_value`, `is_significant`, `ci` and `ci_relative` come from §3.2;
  `ci_relative_method` is `"scas"` (the constant `RELATIVE_CI_SCAS` that C1.10 uses).
  `std_err` stays the standard error of the estimate: HC3 plus P (decision 6).
- Continuous outcomes: P enters `std_err`, the test, `ci` and `ci_relative`;
  `ci_relative_method` stays `"fieller"`.
- No field or flag is added. The docstring's "Known issues" section is rewritten.

## 7. Validation

- **Unit tests** (`tests/test_lin_score.py`): reduction to `two_sample_score_z` with a constant
  covariate; the restricted fit of §3.1 against a constrained least-squares solve; the limits
  satisfy |Z| = z; test–interval agreement; the edge cases of §4. The R-pinned HC3 tests
  (`tests/test_stats_regression.py`) add P from per-arm slopes;
  `tests/test_frequentist_edge_cases.py` checks the engine's binary route against `lin_score_z`.
- **Calibration** (`tests/calibration/test_lin_adjustment.py`): the binary cells evaluate the
  score (`_binary_arm`, `_score_z` on counts), the other cells add P; `C1_13` is gone;
  `HEAVY_TAILS` (31) and `NEAR_TOLERANCE` (80) are recomputed by the calibration note's rule; the
  arrays are checked against the engine for both routes.
- **R oracle**, notebook 17 (base R, 291 checks, about 15 s): the restricted fit by `lm` on the
  design with the restriction substituted, the weights from each arm's `lm` design, eq. (3) by
  `uniroot` on its decreasing branch, the limits by `uniroot`; FOE's p-value, decision, `ci` and
  `ci_relative` on 14 data sets (two with a step-shaped conversion curve) and a constant-covariate
  case against C1.9's closed form; four binary cells on R's draws, within 4 MC standard errors.
  Notebooks 01, 08 and 14 add P to their HC3 references; their binary Lin checks moved to 17.

## 8. Sources

- Lin, W. (2013). Agnostic notes on regression adjustments to experimental data: reexamining
  Freedman's critique. Annals of Applied Statistics 7(1), 295–318; arXiv:1208.2301v2 (published
  version). Tier 1. Interacted estimator (§2.2), Theorem 2 (§5), remark (iv).
- Ye, T., Shao, J., Yi, Y., Zhao, Q. (2023). Toward better practice of covariate adjustment in
  analyzing randomized clinical trials. Journal of the American Statistical Association;
  arXiv:2009.11828 (arXiv non-exclusive licence). Tier 1, read in the arXiv PDF: condition (C1)
  (§2.1), estimator eq. (7), Theorem 2 eq. (16), robust variance eq. (19) and the contrast SE
  (§3.4). Equation numbers are from the arXiv version; the journal version's are not checked.
- Laud, P. J. (2017). Equal-tailed confidence intervals for comparison of rates. Pharmaceutical
  Statistics 16(5), 334–348; accepted manuscript, White Rose eprints 116496. Tier 1 (C1.9).
  Eq. (3), the corrected score.
- The statistic of §3.2, the binomial variance and third moment at a restricted least-squares fit
  of the interacted regression, is FOE's construction from the three sources above. No source
  states it. It is checked by the calibration cells and the R oracle, not by a paper.

## 9. Decisions

1. **Binary outcomes get the skewness-corrected score of §3.2** (test, `ci`, `ci_relative`): the
   only candidate that holds the grid (§5). Alternative: a wild bootstrap, which needs draws and a
   seed in a stateless engine; the C1.11 note (§4.3) found the bootstrap no better than the
   analytic corrections on skewed data.
2. **Restricted fit by least squares** (§3.1, closed form): it holds the grid, and the
   quasi-likelihood fit costs 8–15 times as much per interval search for limits that agree to
   about 0.1% of the rate (§5.5). Alternative: restricted quasi-likelihood (iteratively reweighted
   least squares), which matches C1.10's intervals exactly when the covariate is constant and
   needs a guard where a fitted rate nears 0 or 1.
3. **Laud's N/(N − 1) factor is included**, so that with a constant covariate the test is C1.9's
   and C1.10's at θ₀ = 0. Alternative: leave it out, as the prototype did (§5).
4. **Binary means every outcome value is 0 or 1**, detected from the data. An outcome that is
   binary only by accident gets the binomial route, which is then the right model for those
   values. Alternative: a parameter (`outcome_type`), which a caller can get wrong.
5. **The population term P for every outcome** (§3.4): the estimand is the effect in the
   population the rows were drawn from, which is what a decision to ship acts on, and the
   binomial score of decision 1 already treats rows as draws from that population. Lin's
   Theorem 2 covers the effect on the sample's own users, for which the sandwich alone is valid
   (and conservative). Alternative: a parameter to report that sample effect.
6. **`std_err` stays the Wald standard error (HC3 + P)** for every outcome. The score has no
   standard error of its own. Alternative: the width of `ci` divided by 2z, which hides the skew
   the interval carries.
7. **An arm that is fit exactly gives nan** on both routes (§4).
8. **Release:** a `fixed` fragment (`changes/lin-adjustment-unequal-arms.fixed.md`) in the next
   minor release: p-values and intervals change for binary outcomes and, when the slopes differ,
   for every outcome.
