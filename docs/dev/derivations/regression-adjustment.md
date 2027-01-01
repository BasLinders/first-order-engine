# Regression adjustment with several covariates (roadmap items B5 and C3.1)

Status: **decisions made 2026-12-27 (§12), the lead option in each. Implemented (§13).** Sources checked at the tiers listed in
§11. Prototype in §9.

B5 (CUPED with several covariates, and CUPAC) lands as C3.1 (generalised regression adjustment), so
they share one note. The note extends `run_lin_adjustment`, Lin's interacted estimator, from one
covariate to several. It settles the variance estimator, binary outcomes, missing covariate values,
and two gating checks (covariate imbalance, leakage). It also says what a prediction covariate
(CUPAC) needs.

## 1. What is missing today

`FrequentistEngine.run_lin_adjustment(df, target_kpi, pre_period_kpi, ...)` fits Lin's regression
with one covariate. It reports each challenger's effect at the covariate mean with:

- an HC3 standard error plus the variance of the covariate mean (C1.13);
- for binary outcomes, a skewness-corrected score test and score intervals (C1.13).

Several things are missing:

- **More than one covariate.** A pre-period metric, a few user attributes and a prediction
  column cannot be used together.
- **Missing covariate values.** Rows without a covariate value are dropped. Users new to the site
  have no pre-period metric, so dropping them changes the population. Zhao & Ding (§6) show the
  complete-case estimator is inconsistent unless missingness is unrelated to the outcomes.
- **No check that the covariates are pre-treatment.** A covariate affected by the change, or one
  that is the outcome under another name, biases the estimate. Nothing flags it.
- **No power found in the single-covariate score test.** With a skewed covariate the shipped
  binary score test is conservative: 2.0–2.4% at a nominal 5% with a 1% conversion rate (§5.3).
  Adjusting then costs power against not adjusting. (Repaired by C3.1b, §5.5.)

`apply_cuped` (one pooled coefficient, Deng et al. 2013) writes an adjusted column and runs no
test. The per-arm-sums form (`foe.stats.adjusted_mean`, B2) serves the sequential and continuous
engines with one covariate.

## 2. Definitions

- Arms a = 0 (control), 1, …, k; n_a rows in arm a, N in all.
- Covariates: x_i ∈ ℝ^p, centred at the mean over all N rows.
- Per arm, the least-squares fit of y on (1, x): m_a (the arm's fitted mean at the centre) and
  slopes b_a ∈ ℝ^p.
- c_i: the weight of row i in m_a, that is m_a = Σ c_i y_i, with c_i = e₁′(D_a′D_a)⁻¹d_i and
  D_a the arm's design (rows d_i = (1, x_i′)).
- h_i: the leverage of row i in its arm's fit; e_i its residual.
- S = Σ_i x_i x_i′ / N²: the spread of the covariate mean.

## 3. The estimator

Lin (2013) fits the fully interacted regression y ~ 1 + Z + x + Z·x (covariates centred). The
coefficient of challenger j's dummy is τ̂_j = m_j − m_0. Fitting each arm on its own gives the
same estimate (Lei & Ding 2021, §1.2); the code already fits it that way for one covariate.
Nothing changes for p > 1 but the width of x.

The estimand is the population average effect. When the challenger changes the slopes, the
sample's covariate mean varies too. Ye, Shao, Yi & Zhao (2023, §3.4) add its variance; for p
covariates the term is

  Var(τ̂_j) = Var_HC(m_j) + Var_HC(m_0) + (b_j − b_0)′ S (b_j − b_0),

which reduces to C1.13's (b_j − b_0)² Σ(x − x̄)²/N² at p = 1. In the prototype, leaving the term
out raises the non-coverage from 5.8% to 6.9% (20,000 rows, 20 covariates, heterogeneous slopes on
three of them, §9.1).

## 4. Variance with several covariates

### 4.1 Which HC

Var_HC(m_a) = Σ c_i² e_i² w_i with w_i = 1 (HC0), 1/(1 − h_i) (HC2) or 1/(1 − h_i)² (HC3)
(Lei & Ding §2.2, which states the HC0–HC3 rescalings of MacKinnon & White 1985).

Lei & Ding prove every HCj asymptotically conservative (Theorem 5). In finite samples, though,
"all estimators, except the HC3 estimator, tend to underestimate the true sampling variance for
large p", and they recommend HC3 (§4.3). The prototype agrees (§9.1, normal outcome, 20/80
split):

| Rows | Covariates | HC0 | HC2 | HC3 |
|---|---|---|---|---|
| 500 | 5 | 6.2% | 5.3% | 4.2% |
| 500 | 20 | 7.6% | 4.6% | 2.8% |
| 500 | 50 | 12.2% | 4.1% | 0.6% |
| 2,000 | 50 | 6.7% | 5.3% | 4.2% |
| 20,000 | 50 | 5.1% | 4.7% | 4.5% |

HC3 never exceeds the nominal level on these outcomes; it is conservative when covariates are many
against the smaller arm (0.6% at 100 rows in the smaller arm and 50 covariates). FOE uses HC3
today, so keeping it changes nothing for one covariate.

### 4.2 Too many covariates

Lin's estimator is asymptotically normal for p = o(n^{1/2}) when the leverages are balanced (Lei &
Ding, Corollary 2(i)); their bias-corrected estimator (eq. (7)) extends this to
p = o{n^{2/3}/(log n)^{1/3}} (Theorem 4). In the prototype the correction moves non-coverage by at
most 0.3 points (§9.1).

Valid is not the same as useful. With 500 rows and 50 covariates the adjusted standard error is
0.98 times the unadjusted one on a normal outcome (20/80 split) and 1.63 times on a heavy-tailed
one: the estimated slopes cost more than they explain. At 2,000 rows the same covariates give
0.59 and 1.01.

An arm with p + 1 rows or fewer is fit exactly; `ols_hc3` then returns nan standard errors.

## 5. Binary outcomes

### 5.1 The score test with p covariates

C1.13's score (`foe.stats.regression_score`) needs only the arm fits. Under H₀: m₁ − R m₀ = θ the
restricted fit moves each arm along the first column of (D_a′D_a)⁻¹, in closed form for any p.
V uses the binomial variance μ_i(1 − μ_i) at the restricted fitted values, μ₃ the binomial third
moment, and V gains (b₁ − R b₀)′ S (b₁ − R b₀). The generalisation is mechanical.

### 5.2 It holds its level

Across 24 designs (§9.2: 2,000 or 20,000 rows, 1, 5 or 20 covariates, half of them skewed,
conversion rates 1% and 5%, splits 50/50 and 10/90) the score rejects at most 4.6% at a nominal
5%. The HC3 z-test reaches 10.8% (2,000 rows, 10/90, 1%, one covariate) and 7.5% with five
covariates, with nearly all of it in one tail: the defect C1.13 fixed.

### 5.3 It is conservative when the rate is not linear in the covariates

The binomial variance at a linear fit is right when E[y | x] is linear in x. With skewed or strongly
predictive covariates the conversion rate is far from linear (43% of fitted values below 0 at a
1% rate with lognormal covariates), and the score's variance exceeds the estimator's:

| Design (5 covariates, 20,000 rows, 50/50) | Score size | HC3 size | Score V / unadjusted V | HC3 V / unadjusted V |
|---|---|---|---|---|
| Half lognormal, 1% base rate | 1.5% | 5.2% | 1.09 | 0.72 |
| Normal, strong slopes, 1% | 2.4% | 4.8% | 1.15 | 0.93 |
| Binary covariates, 2% base rate | 4.5% | 5.2% | 0.93 | 0.86 |
| Normal, strong slopes, 40% | 3.7% | 4.4% | 0.73 | 0.68 |

In the first two rows the adjusted score test has *less* power than the unadjusted test, while the
estimator's true variance is 7–28% smaller. The single-covariate test that ships (C1.13) does the
same with one lognormal covariate: 2.0–2.4% at a nominal 5% with a 1% rate (20,000 rows).

### 5.4 Two repairs tried

- **Variance from the residuals** (Σ c_i² r_i² at the restricted fit, third moment Σ c_i³ r_i³):
  the small arm's own conversions then drive V, as in the Wald test. It rejects 12.3% at 2,000
  rows, 10/90, 1%.
- **Binomial variance plus a pooled misspecification term** (a linear fit over both arms' rows of
  r_i² − μ_i(1 − μ_i)): closer to nominal with equal arms (3.2–3.8% against the score's
  1.5–2.8%), but 6.7% with 2,000 rows, 10/90 and skewed covariates.

Neither was ready when several covariates landed, so the valid but conservative score was kept (§12,
decision 4). §5.5 replaces it.

### 5.5 The cause and the repair (C3.1b) { #residual-variance }

**Status: implemented 2027-01-01.**

The cause is not the misspecification itself but the clipping of fitted values to [0, 1]. For a
least-squares fit μ̂ of y ∈ {0, 1} with an intercept, Σy = Σμ̂ and Σyμ̂ = Σμ̂², so

  Σ(y_i − μ̂_i)² = Σy_i − Σμ̂_i² = Σ μ̂_i(1 − μ̂_i).

The binomial variance at the linear fit *is* the residual variance, whether or not E[y | x] is linear,
as long as negative fitted values keep their negative terms. Clipping sets those terms to 0. At a 1%
rate with lognormal covariates (10,000 rows, 10/90) this made V 1.77 times the unadjusted variance,
where the estimator's variance is 0.77 times.

Without clipping V can become negative away from the null, where the restricted mean approaches 0
while the slopes stay. So per arm, with m̃ and b̃ the restricted fit, x̄_a the arm's covariate means,
M = m̃ + b̃′x̄_a clipped to [0, 1], ȳ_a the arm's rate and e_i = b̃′(x_i − x̄_a):

  s = min{1, √[M(1 − M) / (ȳ_a(1 − ȳ_a))]},  u_i = M + s e_i,

  v_a = max{ Σ c_i² u_i(1 − u_i),  Σ c_i² · max(M(1 − M) − s² mean(e_i²), 0) },

  V = N/(N − 1) · (v_1 + R² v_0) + (b̃_1 − R b̃_0)′ S (b̃_1 − R b̃_0).

- **The shrinkage s** keeps the variance explained a fixed share of M(1 − M) when the arm's restricted
  mean is further from ½ than its rate.
- **The second term in the maximum** gives every row the arm's mean residual variance. The first
  weights rows by their own c_i² and can fall below 0 in a small arm with a conversion far out.
- **The third moment** keeps clipped values, now of u_i. No identity like the one above holds for it,
  and the unclipped form rejects more often (8.1% against 6.5% with 20 covariates, 2,000 rows, 10/90).
- **With a constant covariate** nothing changes: the score is still the two-sample score test.

Size at a nominal 5%, 10,000 rows, 10/90 (prototype, 4,000 experiments a design, MC SE 0.34%):

| Covariates, base rate | No adjustment | Before | Now |
|---|---|---|---|
| 5, two of them lognormal, 1% | 5.2% | 0.7% | 3.7% |
| 1 lognormal, 1% | 5.5% | 1.4% | 3.8% |
| 5 normal, 1% | 5.6% | 3.7% | 5.4% |
| 5, two of them lognormal, 5% | 4.7% | 2.8% | 4.5% |
| 5 binary, 2% | 4.9% | 4.0% | 4.3% |

Power at a 30% lift, 20,000 rows (2,000 experiments a design, MC SE at most 1.1%):

| Covariates, base rate | Split | No adjustment | Before | Now |
|---|---|---|---|---|
| 5, two of them lognormal, 1% | 50/50 | 30.0% | 9.2% | 36.0% |
| | 10/90 | 14.5% | 1.9% | 14.2% |
| 1 lognormal, 1% | 50/50 | 36.9% | 19.8% | 45.8% |
| | 10/90 | 15.8% | 3.6% | 15.4% |
| 5 normal, 1% | 50/50 | 51.0% | 46.1% | 51.0% |
| | 10/90 | 24.2% | 17.4% | 23.6% |
| 5, two of them lognormal, 5% | 50/50 | 96.5% | 99.0% | 99.2% |
| | 10/90 | 63.0% | 66.4% | 77.6% |
| 5 binary, 2% | 50/50 | 81.2% | 81.7% | 82.0% |
| | 10/90 | 43.5% | 40.9% | 43.0% |

Adjusting no longer costs power beyond the simulation error. Where it gains nothing, either the
covariates explain little (normal and binary, 1–2%) or the small arm has few conversions (1% with
10/90): there the second term of the maximum keeps V above the estimator's variance, 0.80 against 0.76
times the unadjusted one in the second row. With about two conversions expected in the small arm
(2,000 rows, 10/90, 1%) the score stays conservative, 1.1–2.0%, as the unadjusted test is (2.7–3.3%).

Over 62 designs without the power ones (250 to 10,000 rows, splits 10/90 to 90/10, rates 1–70%, 1 to
20 covariates, slopes in one arm only, effects of 0 and 30%, difference and ratio; 4,000 experiments
each) the largest two-sided error is 5.4% and the largest single tail 2.9%. Variants on the same
designs:

| Variance | Largest error | Largest tail |
|---|---|---|
| clipped (before) | 5.2% | 3.0% |
| unclipped, no bound | 5.9% | 3.6% |
| unrestricted slopes, shrunk | 8.6% | 6.8% |
| restricted slopes, shrunk, without the maximum | 5.8% | 3.5% |
| **the same with the maximum (implemented)** | **5.4%** | **2.9%** |

The restricted slopes matter: with the unrestricted ones a small arm's own conversions drive V, as in
the Wald test. In a separate run the mean residual variance M(1 − M)(1 − R²) for every row, with the
unrestricted slopes' R², reached 8.4% with 20 covariates.

Z is not always decreasing in θ. On 4,000 data sets made to be hard, with arms down to 8 rows, it crosses the
critical value more than once in 161, of which 156 have an arm of 8 rows; the test and the interval
disagree about 0 in 3, all with 8 rows.

## 6. Missing covariate values

Zhao & Ding compare five strategies. The missingness-indicator method fills a missing value with 0
and adds, per incomplete covariate, an indicator of missingness, both entering Lin's interacted
regression (their eq. (10)). It is consistent and at least as efficient as the complete-covariate
analysis and single imputation (Prop. 4, Prop. 7), the estimate and robust standard error do not
depend on the fill value (Lemma 3), and it needs no model of the missingness: missingness may
depend on the covariates and the potential outcomes, but not on the assignment (their Condition 2).
Deng et al. (§4.2) handle users without pre-period data the same way: "define another covariate
that indicates whether or not a user appeared in the pre-experiment period".

In the prototype (§9.3; missingness of the strongest covariate depending on its own value), the
indicator method covers 94.3–95.7% and its standard error is 0.92–0.94 times that of dropping the
covariate.

Condition 2 holds for pre-period covariates by construction. Missingness of an in-experiment
covariate can depend on the arm; the imbalance check (§7.1) includes the indicators, so it would
catch that.

## 7. Checks

### 7.1 Covariate imbalance

Under randomization the covariate means are equal in expectation across arms. A clear difference
means the covariate was measured after assignment (and the change moved it), or the assignment
was broken. Either way the adjusted estimate is biased, so the roadmap makes this gating
(`covariate_imbalance`).

Morgan & Rubin (2012, eqs. (5)–(6)) measure balance by the Mahalanobis distance of the mean
differences with the covariance of the covariates *over all units*, which under randomization is the
exact covariance of the mean differences. It is χ²_p when the means are close to normal (§3). For
k challengers, stack the k differences against the shared control:

  M = d′ [C ⊗ S_x]⁻¹ d,  C = diag(1/n_1, …, 1/n_k) + 1/n_0,

with S_x the covariance of all rows (divisor N − 1), referred to χ² with pk degrees of freedom.

With per-arm covariances in place of S_x the test over-rejects in small samples: 2.7% at a nominal
0.1% with 500 rows, 20 covariates and four arms (§9.4). With S_x it rejects 0.03–0.14% in every
design, down to 200 rows with 20 covariates.

### 7.2 Leakage

A covariate that is the outcome, or nearly so, makes the adjustment absorb the effect.
`covariate_leakage_suspected` (gating, as in the roadmap): some covariate equals the outcome on
every row of an arm, or the control arm's fit has R² ≥ 0.99. A pre-period metric rarely explains
99% of a user-level outcome; the threshold is a guard, not a test.

## 8. Prediction covariates (CUPAC)

A prediction of the outcome from pre-period data is one more covariate. It is valid when its model
was trained without the experiment's outcomes and uses only pre-treatment inputs (Deng et al. §4.3:
covariates must be "independent of the experiment's effect"). The checks of §7 apply to it as to
any covariate. Training the model on the experiment's own data needs cross-fitting, which is C3.2.

## 9. Prototype

Covariates: half lognormal (centred), half normal. Continuous outcome: heteroskedastic normal
errors, or lognormal (shape 1.5) errors; slopes 0.6 in the control and 0.9 in the challenger on
three covariates, the rest noise. Interval: two-sided 95%. 4,000 experiments a design (1,000 at
20,000 rows).

### 9.1 Continuous outcomes

- Non-coverage (both tails), normal errors: HC3 0.6–5.8%, HC2 4.1–5.3%, HC0 4.6–12.2%.
- Lognormal errors with a 20/80 split: HC3 up to 7.7% (7.4% with one covariate). This is the known
  heavy-tail limit of every test of means (C1.13 note, §5).
- Leaving out the population term: up to 6.9% where HC3 with it gives 5.8%.
- Lei & Ding's bias correction changes non-coverage by at most 0.3 points.
- Standard error over the unadjusted one, normal errors: 0.58–0.65 with five covariates; 0.98 with
  50 covariates and 500 rows (20/80).

### 9.2 Binary outcomes

Size under H₀, 24 designs (§5.2), and the ratios of §5.3. The score's largest is 4.6%; HC3's 10.8%.

### 9.3 Missing values

2,000 experiments a design, 500 to 20,000 rows, 50/50 and 20/80: indicator method 4.3–5.8%
non-coverage; standard error 0.92–0.94 times dropping the covariate.

### 9.4 Imbalance check

20,000 experiments a design, at levels 0.001 and 0.01:

| Rows | Covariates | Arms (control share) | Per-arm covariance | Pooled S_x |
|---|---|---|---|---|
| 500 | 20 | 4 (25%) | 2.74% | 0.07% |
| 500 | 20 | 2 (80%) | 1.77% | 0.14% |
| 2,000 | 20 | 4 (25%) | 0.28% | 0.08% |
| 20,000 | 20 | 4 (25%) | 0.15% | not run |

## 10. Output and API

- `run_lin_adjustment(df, target_kpi, pre_period_kpi, ...)`: `pre_period_kpi` takes one column name
  or a list. The row (`LinAdjustmentRow`) keeps its fields and gains:
  - `covariates` (the columns used, with the missingness indicators);
  - `variance_ratio`, the adjusted over the unadjusted variance, for reference.
- `missing`: `"indicator"` (default) or `"drop"` (today's behaviour).
- Flags: `covariate_imbalance` and `covariate_leakage_suspected` (gating).
- The input hash covers every covariate column.
- The sums form (B2) and a user-level entry in `analyze()` are not part of this item (§12,
  decision 9).

## 11. Sources

| Source | Tier | Read |
|---|---|---|
| Lin (2013), arXiv:1208.2301 | 1 | Read for C1.13: interacted estimator, sandwich variance |
| Ye, Shao, Yi & Zhao (2023), arXiv:2009.11828 | 1 | Read for C1.13: the covariate mean's variance, §3.4 |
| Lei & Ding (2021), *Regression adjustment in completely randomized experiments with a diverging number of covariates*, Biometrika; arXiv:1806.07585 | 1 | §1–§4.5: conditions (Cor. 2, Thm 4), bias correction eq. (7), HC0–HC3 (§2.2), HC3 recommendation (§4.3) |
| MacKinnon & White (1985) | 2 (via Lei & Ding §2.2) | Paywalled; the HC rescalings as Lei & Ding state them |
| Zhao & Ding, *To adjust or not to adjust? Estimating the average treatment effect in randomized experiments with missing covariates*, arXiv:2108.00152 | 1 | §1–§4: eq. (10), Lemma 3, Prop. 4 and 7, Condition 2; §7.4 |
| Deng, Xu, Kohavi & Walker (2013), WSDM (authors' copy) | 1 | In full: θ pooled (§3.2.2), covariate choice (§4.1), missing pre-period data (§4.2), §4.3 |
| Morgan & Rubin (2012), *Rerandomization to improve covariate balance in experiments*, Annals of Statistics; arXiv:1207.5625 | 1 | §3: Mahalanobis distance eqs. (5)–(6), χ²_k under normal means |
| Laud (2017) | 1 | Read for C1.10/C1.13: corrected score, eq. (3) |

## 12. Decisions

Made 2026-12-27: the lead option in each. Each states what was chosen, then the alternatives.

1. **Variance: HC3 with the population term generalised** (§3, §4.1). It holds the level in every
   continuous design and is what ships for one covariate. Alternatives:
   - HC2, tighter when covariates are many (4.1% against 0.6% at 500 rows and 50 covariates) but
     5.3% at 500 rows and 5 covariates;
   - HC3 with Lei & Ding's bias correction (no visible gain in the prototype).
2. **Many covariates: a diagnostic flag `many_covariates`** when p + 1 exceeds the square root of
   the smallest arm's rows (Lei & Ding's regime), and refusal when an arm has p + 1 rows or fewer.
   Alternatives: refuse above the square-root bound; no flag.
3. **Report `variance_ratio`** (adjusted over unadjusted variance), so a costly adjustment is
   visible; it never switches the analysis. Alternative: not reported.
4. **Binary outcomes with several covariates: the generalised score test (§5.1)**, valid in every
   design, with its conservatism documented and `variance_ratio` showing the power cost; better
   power is a follow-up item (C3.1b, done: §5.5) that also fixes the single-covariate case (§5.3).
   Alternatives:
   - one covariate only for binary outcomes until the follow-up;
   - the HC3 z-test when the smaller arm expects enough conversions, the score otherwise (needs a
     threshold; HC3 is still 5.8% at 20 expected conversions);
   - the pooled-misspecification score (§5.4) after more work on unequal arms.
5. **Missing covariate values: the missingness-indicator method by default** (§6), `missing="drop"`
   to keep today's rows. Changes results for data with missing covariate values. Alternative:
   keep dropping by default, indicator as an option.
6. **`covariate_imbalance` (gating): the Mahalanobis distance with the pooled covariance, all
   challengers jointly, χ² with pk degrees of freedom, at 0.001** (§7.1), over the covariates and
   indicators. Alternatives:
   - per-covariate tests at 0.001/p (Bonferroni);
   - diagnostic instead of gating.
7. **`covariate_leakage_suspected` (gating)** when a covariate equals the outcome on every row of an
   arm or the control's R² ≥ 0.99 (§7.2). Alternative: diagnostic.
8. **CUPAC as a covariate** (§8); cross-fitting stays in C3.2. `apply_cuped` keeps working and its
   docstring points to `run_lin_adjustment`. Alternative: deprecate `apply_cuped`.
9. **Scope: `run_lin_adjustment` only.** Several covariates in the per-arm-sums form (sequential
   and continuous engines) and a user-level entry in `analyze()` with `AnalysisPlan.covariates`
   are follow-ups. Alternative: the sums form in this item too (per-arm sums of x and the p × p
   cross-products, no HC3 leverages, so a different variance).
10. **Validation:** a calibration module on §9's designs (gated: non-coverage, binary size,
    imbalance size at 0.001; reference rows: variance ratio, the conservatism of §5.3) and an R
    notebook in base R (the arm fits by `lm`, HC3 written out, the score's restricted fit by hand,
    the Mahalanobis distance by `mahalanobis` with the pooled covariance).

## 13. Settled during implementation

- **API.** `run_lin_adjustment(df, target_kpi, pre_period_kpi, ..., missing="indicator")`:
  `pre_period_kpi` is one column name or a list. `LinAdjustmentRow` gains `covariates`,
  `variance_ratio` and `covariate_imbalance_p_value` (with defaults, so older JSON still
  validates). The flags are `covariate_imbalance` and `covariate_leakage_suspected` (gating) and
  `many_covariates` (diagnostic, after the triggered-analysis flags). Refused: an empty list, a
  column named twice, the outcome among the covariates, a `missing` other than "indicator" or
  "drop".
- **An arm fit exactly is not refused** (decision 2 said it would be). Its rows still get nan
  standard errors, p-values and limits, and the other arms are unaffected, as since the native
  rewrite (`test_lin_exactly_fit_variant_is_undefined_and_isolated`). Refusing would let one
  stray label stop every comparison of the experiment.
- **Score helper.** `foe.stats.regression_score.binary_arm` takes one column or a matrix. The
  slopes `b` and the rest of the inverse's first column `a0` are vectors; the old scalar `a01`
  is gone. The arm's centred cross-product matrix is inverted by a pseudoinverse after scaling to
  unit diagonal, so a covariate constant within an arm gets slope 0 as before. `spread` is a
  p × p matrix or, for one covariate, a number. `lin_score_variance` gives the score's V for
  `variance_ratio`. One covariate gives the same numbers as before: the single-covariate unit
  tests and R notebook 17 pass unchanged.
- **Centring.** A covariate column with no missing values among the rows used is centred on its
  mean over all rows with a value, as the one-covariate version did. A filled column and its
  indicator are centred on the rows used. `missing="drop"` reproduces the earlier rows and
  results exactly.
- **Indicators.** One per covariate with missing values among the rows used, labelled
  "<column> missing" and placed after its column. An indicator equal to an earlier one is left
  out (Zhao & Ding §3.4).
- **Imbalance check** over the rows used, the covariates and indicators, every arm with rows.
  The covariates are scaled to unit variance and the pooled covariance inverted by a
  pseudoinverse, with degrees of freedom rank × k. It is None without covariate variation. The
  p-value is the same on every row.
- **Leakage.** A covariate whose values equal the outcome on every row of some arm. Or the
  interacted fit's R² on the control rows (the control's own fit) at least 0.99, when the
  control has more than p + 1 rows and its outcome varies.
- **`many_covariates`** counts the indicators: q > √(smallest arm's rows) − 1.
- **`variance_ratio`.**
  - Continuous outcomes: `std_err`² over s₁²/n₁ + s₀²/n₀.
  - Binary outcomes: the score's V at no effect over the two-sample score test's
    p̂(1 − p̂)(1/n₁ + 1/n₀)N/(N − 1).
- **Input hash.** One covariate hashes as before ("covariate"), so existing hashes do not change.
  Several hash as "covariate 1", "covariate 2", and so on.
- **Calibration module** `tests/calibration/test_adjustment_rates.py`: 14 designs of 2,000
  experiments, about 70 s on 8 processes. On a 4-core CI runner the first version ran for over
  20 minutes; each worker now runs with one BLAS thread, as a thread per core in every process
  oversubscribes the cores (the likely cause, to be confirmed on CI). The
  binary designs use 2,000 and 5,000 rows (20,000 cost 70% of the time and tested nothing the
  smaller ones do not).
  - Non-coverage 2.6–5.15% over the continuous and missing-value designs (gate 5% + 4 MC SE).
  - The binary score's size at a 5% rate 2.85–3.55%.
  - The imbalance check's size 0–0.3% at 0.1%.
  - Reference rows: `variance_ratio` 0.21–0.32 on the continuous designs, 0.48–0.51 with the
    strongest covariate partly missing, 0.84–0.89 on binary outcomes at 5%, and 1.10–1.13 at
    1%. At 1% the score rejects 1.65–1.9% at a nominal 5% (§5.3). C3.1b changed these binary
    values, and the module now has 19 designs (about 2 minutes on 12 processes). The score rejects
    4.0–4.5% at a 5% rate, 3.9–5.1% at 1%, and 3.65–4.5% with slopes in the control only; these are
    gated. `variance_ratio` is 0.73–0.79 at 5% and 0.74–0.87 at 1%. With a 30% lift at a 1% base rate
    (20,000 rows, 50/50) the adjusted test rejects 95.9% and the unadjusted one 86.8%.
- **R notebook 29**: 882 checks in base R, about 1 s (954 since C3.1b).
  - Continuous outcomes: the interacted regression by `lm.fit`, with HC3 and the covariate
    means' term written out, Fieller by `polyroot`, and the indicators built in R.
  - Binary outcomes: the score's restricted fit as constrained least squares, evaluated at FOE's
    interval limits.
  - Checks: the Mahalanobis test by `mahalanobis` and the control's R² by `lm`, with the flags.
