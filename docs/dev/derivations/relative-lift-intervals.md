# Relative-lift confidence intervals (roadmap item C1.5)

Status: **implemented 2026-12-12.** The Fieller interval (§3.1, tier 2) and the MOVER interval
(§3.3, tier 1) are implemented as described in §5 and validated as in §6. The log-ratio interval
(§3.2) is deferred until it has a second open source. §7 records what has been checked and what is
still open. Since C1.10 (2026-12-15) `run_synthesis` reports the skewness-corrected score interval
for the ratio instead ([fixed-horizon score note](fixed-horizon-score.md)); Fieller's interval
stays for Lin's adjustment and MOVER for `BoschlooEngine`.

## 1. Audit: how FOE reports relative lift today

| Where | Relative lift | Interval |
|---|---|---|
| `run_synthesis` → `FrequentistResult` | `uplift = diff / p_ctrl` (point only) | `ci_diff`, absolute scale only |
| `BoschlooEngine` → `BoschlooResult` | `uplift` (point only) | `ci_diff`, Newcombe, absolute scale only |
| `run_lin_adjustment` | `relative_lift = ate / control_mean` (point only) | absolute scale only |
| `BayesianEngine.simulate_uplift_distributions` | posterior draws of `(p1 - p0) / p0` | correct by construction (draws of the ratio) |
| `VizEngine.get_frequentist_forest_plot(labels, uplifts, conf_intervals)` | relative | **whatever the caller passes** |

FOE never computes a relative-lift interval. A caller who wants one can only take it from
`ci_diff`. The forest plot invites this: it pairs relative `uplifts` with `conf_intervals`, and the
only intervals FOE returns are absolute. A caller then either mixes scales (absolute bounds around a
relative point), or divides `ci_diff` by the observed control rate. This audit calls the second
construction the **naive interval**:

$$
\left(\frac{d - z\,\mathrm{SE}_d}{\hat p_0},\ \frac{d + z\,\mathrm{SE}_d}{\hat p_0}\right),\qquad
d = \hat p_1 - \hat p_0,\quad \mathrm{SE}_d^2 = v_0 + v_1,\quad v_j = \frac{\hat p_j(1-\hat p_j)}{n_j}.
$$

It treats $\hat p_0$ in the denominator as known. Under the delta method the variance of
$\hat p_1/\hat p_0$ is $(v_1 + R^2 v_0)/p_0^2$ with $R = p_1/p_0$, but the naive interval uses
$(v_1 + v_0)/p_0^2$. It is therefore too narrow when $R > 1$ and too wide when $R < 1$, and the error
does not shrink as $n$ grows. At $R = 1$ the two agree, so the naive interval excludes 0 exactly when
the z-test rejects: **significance decisions are unaffected; the stated range of the lift is not.**

### Simulated coverage (nominal 95%, two-sided, equal arms, 200,000 replications per cell)

Coverage of the true lift $p_1/p_0 - 1$. Each tail should miss about 2.5%.

| $p_0$ | n per arm | true lift | naive | log-ratio delta | Fieller |
|---|---|---|---|---|---|
| 0.03 | 5,000 | −50% | 99.4% | 95.1% | 94.9% |
| 0.03 | 5,000 | −20% | 97.2% | 95.1% | 95.0% |
| any of 0.01, 0.03, 0.10 | 1k–50k | 0% | 94.9–95.1% | 95.0–96.1% | 94.9–95.5% |
| any | 1k–50k | +10% | 93.7–93.9% | 94.9–96.1% | 95.0–95.5% |
| any | 1k–50k | +30% | 91.2–92.0% | 95.0–96.0% | 94.9–96.0% |
| 0.03 | 5,000 | +100% | 83.0% | 95.0% | 94.9% |

Conclusion: the bug is real, but not inside FOE's computations. It sits in the interface: FOE
reports no correct relative interval, and its forest plot accepts the naive one. The fix is to
compute a relative interval and report it next to every relative lift. The downstream consumer
should be checked for `ci_diff / p_ctrl` or for passing `ci_diff` to the forest plot.

The script is kept outside the repo for now. It becomes the first entry of the calibration suite
(C1.3) when that suite exists.

## 2. Estimand

$\theta = \mu_1/\mu_0 - 1$: the relative lift of a challenger over control, where $\mu_j$ is the arm
mean (a conversion rate, a per-visitor mean, or a covariate-adjusted mean). Defined only when
$\mu_0 \neq 0$. Identification follows from randomization: each arm mean is an unbiased estimate of
the population mean under that arm. Nothing beyond the assumptions of the existing absolute analysis
is needed.

## 3. Estimators

### 3.1 Fieller interval (proposed default)

Source: Fieller, E. C. (1954). Some problems in interval estimation. *Journal of the Royal
Statistical Society, Series B*, 16(2), 175–185. doi:10.1111/j.2517-6161.1954.tb00159.x.
Checked at tier 2: the original is paywalled, and the quadratic, its roots and the three cases
below agree with two independent open sources, Franz (2007, eqs. 3–5) and Deng et al. (2018,
eq. 2, apart from the centre term discussed in §7). Equation numbers in the original not verified.

Let $\hat a = \hat\mu_1$, $\hat b = \hat\mu_0$, with variances $v_a$, $v_b$ and covariance
$c_{ab}$ (zero for independent arms; nonzero for regression-adjusted means). The set of ratios
$R$ for which

$$
\frac{(\hat a - R\hat b)^2}{v_a - 2R\,c_{ab} + R^2 v_b} \le z^2
$$

is the confidence set for $R = \mu_1/\mu_0$. Expanding gives the quadratic
$A R^2 + B R + C \le 0$ with

$$
A = \hat b^2 - z^2 v_b,\qquad B = -2(\hat a\hat b - z^2 c_{ab}),\qquad C = \hat a^2 - z^2 v_a.
$$

- $A > 0$ (control mean significantly different from 0 at level $z$): a bounded interval
  $[R_-, R_+]$, roots of the quadratic. Report $[R_- - 1, R_+ - 1]$.
- $A \le 0$: the set is unbounded, either the whole line or the complement of an interval. FOE
  reports $(-\infty, \infty)$ and raises a diagnostic flag (name decided with Part A; working name
  `relative_ci_unbounded`). Returning an exclusive union would break every consumer that expects a
  pair.
- $z$: $z_{1-\alpha/2}$ two-sided; $z_{1-\alpha}$ for one-sided tests, which return a single bound
  with the other side infinite, matching `compute_interval_difference`. $\alpha$ is the same
  Šidák-adjusted $\alpha$ used for the test.
- $\varphi$ (`reduction_factor`) scales $v_a$, $v_b$ and $c_{ab}$, as it scales $\mathrm{SE}_d$.

**Why Fieller is the default.** With independent arms, $R = 1$ lies in the Fieller set exactly when
$(\hat a - \hat b)^2 \le z^2 (v_a + v_b)$, which is the acceptance region of FOE's unpooled z-test.
So the relative interval excludes 0 exactly when the result is significant. This holds for the
one-sided tests too. The log-ratio interval does not have this property: near the boundary it can
disagree with `is_significant`. In the simulation, Fieller matches the naive interval's coverage at
lift 0, as this equivalence requires.

### 3.2 Log-ratio delta interval (alternative, deferred)

**Deferred.** Only one open source confirms this interval so far (Zou & Donner 2008), and tier 2
needs two. It is not part of the C1.5 implementation; it follows once a second open source is found.

Source: Katz, D., Baptista, J., Azen, S. P. & Pike, M. C. (1978). Obtaining confidence intervals
for the risk ratio in cohort studies. *Biometrics*, 34, 469–474. doi:10.2307/2530610. The
log-ratio interval is usually cited as the paper's "Method C"; not verified, and neither are the
equation numbers or the issue number (§7). Zou & Donner (2008, §3.1) describe the same
interval as the standard textbook procedure for a risk ratio.

$$
\log \hat R \pm z\,\sqrt{\frac{v_a}{\hat a^2} + \frac{v_b}{\hat b^2} - \frac{2c_{ab}}{\hat a\hat b}},
\qquad\text{then } \theta = \exp(\cdot) - 1.
$$

For binomial arms, $v_j/\hat p_j^2 = (1 - \hat p_j)/(n_j \hat p_j)$. Always bounded and always
above $-1$. Needs $\hat a, \hat b > 0$, so it cannot be used for means that can be zero or negative.
Would be offered as `ci_relative_method="log_delta"`. In small samples its tails are unequal: in Zou &
Donner's exact evaluation (2008, Table I; n from 10 to 100 per arm) it covers 96.2% on average, with
2.3% left and 1.5% right tail errors. At FOE's sample sizes (n ≥ 1,000) the simulation in §1 shows
balanced tails.

### 3.3 Small and degenerate counts: MOVER with Wilson limits

Source: Zou, G. Y. & Donner, A. (2008). Construction of confidence limits about effect measures: a
general approach. *Statistics in Medicine*, 27(10), 1693–1702. doi:10.1002/sim.3095. Checked
against the full text (§7).

Given separate $(1-\alpha)$ limits $(l_i, u_i)$ for two independent estimates
$\hat\theta_1, \hat\theta_2$, the limits for $\theta_1 - \theta_2$ are (eqs. 1 and 2):

$$
L = \hat\theta_1 - \hat\theta_2 - \sqrt{(\hat\theta_1 - l_1)^2 + (u_2 - \hat\theta_2)^2},\qquad
U = \hat\theta_1 - \hat\theta_2 + \sqrt{(u_1 - \hat\theta_1)^2 + (\hat\theta_2 - l_2)^2}.
$$

For a risk ratio (§3.1 of the paper), take $\hat\theta_i = \ln \hat p_i$ and $(l_i, u_i)$ the log of
each arm's Wilson limits, then exponentiate $L$ and $U$. The paper recommends the Wilson limits over
delta-method limits on the log scale: the intervals are narrower, coverage stays close to nominal and
the tail errors are about equal (Table I). This makes it the natural relative interval for
`BoschlooResult`, which is aimed at small samples and uses Newcombe's interval (Wilson-based) for the
difference.

**Zero counts are not covered.** With $\hat p_1 = 0$, $\ln \hat p_1$ is $-\infty$ and the formula
is undefined; the paper sidesteps this in its evaluation by replacing $x_i = 0$ with
$\hat p_i = 1/(2n_i)$. That is a convention, not a derivation, so FOE does not adopt it without
review. Options for $\hat p_1 = 0$, $\hat p_0 > 0$:

1. Report the lower bound as −100% (a zero rate is in the challenger's Wilson interval) and the upper
   bound from a ratio construction that admits a zero numerator, such as MOVER applied directly to
   the ratio rather than on the log scale. Needs a primary source (§7).
2. Report no relative interval and set a flag, until option 1 has a reviewed source.

## 4. Edge cases

| Case | Behavior |
|---|---|
| $\hat p_0 = 0$ | `uplift` stays `None`; relative interval `None`. |
| $\hat p_1 = 0$, $\hat p_0 > 0$ | Fieller collapses to a zero-width interval at −100%, and log-scale MOVER is undefined. No relative interval, flag set (§3.3). |
| Control mean not significantly ≠ 0 ($A \le 0$) | $(-\infty, \infty)$ plus flag. |
| One-sided test | One finite bound, the other infinite. |
| $\varphi \ne 1$ | All variances scaled by $\varphi$. |
| Lin-adjusted means | Fieller with the HC3 covariance of the two fitted arm means ($c_{ab} \ne 0$ in general). |
| Continuous per-visitor means | Same Fieller formula with $v_j = s_j^2/n_j$. Normal quantile, as in the existing continuous intervals. Franz (2007) uses a t quantile; at FOE's sample sizes the difference is negligible, but the choice is stated in the docstring. |

## 5. Where it is reported

- New fields `ci_relative: Optional[Tuple[float, float]]` and `ci_relative_method: Optional[str]`
  on `FrequentistResult` and `BoschlooResult`, and the same keys in `run_lin_adjustment`'s output.
- `foe/stats/ratio.py` holds the numerics (`fieller_interval`, `mover_log_ratio_interval`);
  `foe.frequentist` exports `compute_relative_interval` (Fieller, with a covariance term) and
  `compute_mover_relative_interval` for reuse by the continuous engine and the future facades.
- `run_synthesis` uses Fieller with the φ-scaled arm variances, and MOVER in its existing 0%/100%
  fallback. `BoschlooEngine` uses MOVER. `run_lin_adjustment` uses Fieller with the HC3
  covariance of the adjusted arm means.
- A missing or unbounded relative interval is not reported in `warning`, which keeps its
  meaning (a fallback method was used); the None or (-inf, inf) value is the signal, and
  roadmap item A1 adds risk flags for both cases. The change is purely additive.
- JSON: infinite bounds serialize as null and do not round-trip, as for one-sided `ci_diff`
  before this change. The encoding is decided with roadmap item A3.
- `VizEngine.get_frequentist_forest_plot` documents that `conf_intervals` must be on the same scale
  as `uplifts` (pass `ci_relative`), accepts None for a missing interval, and takes `alpha` for the
  caption instead of hard-coding "95%".
- Additive only: no existing field changes meaning, so this is a minor release.

## 6. Validation plan

- **R oracle, Fieller (binomial and means):** invert the Wald test of $H_0\!: \mu_1 - R\mu_0 = 0$
  numerically in R (root-finding over $R$). This is a test inversion, independent of FOE's closed-form
  quadratic. Done in `r_validation/08_relative_lift_intervals.ipynb`, including Lin's adjustment
  with the fit and HC3 covariance computed in R.
- **R oracle, log-delta** (when §3.2 is in scope): an independent implementation of the
  log-scale interval; the planned oracle is listed in `r_validation/README.md`.
- **R oracle, MOVER:** Wilson limits from a score test without continuity correction,
  computed in R and combined on the log scale, plus the worked example published with the method (Zou & Donner 2008, §3.1:
  6/22 vs 112/841, ratio 0.97 to 3.71), which FOE reproduces. Done in notebook 08.
- **Result:** 55 checks, all within $3 \times 10^{-14}$ of R.
- **Hand-computed cases:** a quadratic worked by hand, the closed form $(R - 1 + g)/(1 - g) \pm
  \ldots$ as a separate algebraic route, the published MOVER example, and an unbounded case
  ($A \le 0$), in `tests/test_relative_intervals.py`.
- **Property tests:** the relative interval excludes 0 exactly when `is_significant` (Fieller,
  independent arms); swapping the arms maps $[L, U]$ to $[1/(1+U) - 1,\ 1/(1+L) - 1]$.
- **Calibration:** in the C1.3 suite since 2026-12-14 (`tests/calibration/test_fixed_horizon.py`,
  [calibration note](../design/calibration-gate.md) §6.2). The binomial cells are computed exactly
  and held to the band of a 20,000-replicate cell; the log-normal revenue cell is simulated
  (4,000 replicates); tolerance four Monte Carlo standard errors. Covers lifts of 0% to +100%, n
  from 1,000 to 50,000, low counts (about 10 conversions per arm, where the gate is no
  undercoverage) and log-normal revenue. Unequal arms: §6.4 of the calibration note (C1.10).

## 7. Checked against the literature

### Done (2026-12-12)

| Source | Access | What it confirms |
|---|---|---|
| Franz, V. H. (2007). *Ratios: a short guide to confidence limits and proper use.* arXiv:0710.2024 | Open (arXiv) | The Fieller quadratic and its roots (eq. 4) match §3.1, including the covariance term. Three cases: bounded when $\bar x^2/\hat\sigma^2_{\bar X} > t^2_q$, which is $A > 0$ here, i.e. the denominator's interval excludes 0; otherwise the complement of an interval or the whole line (eq. 5 separates the two). Also gives the untransformed delta-method interval for a ratio (eq. 7) and says it fails when the denominator is near 0. Cites Fieller as the source of the theorem without Fieller's equation numbers. Does not discuss the log-ratio interval. |
| Zou & Donner (2008), full text | Open (author-hosted copy on the first author's university page) | MOVER limits for a difference (eqs. 1–2); the risk ratio built on the log scale from Wilson limits (§3.1); the log-scale delta interval as the standard textbook formula, with unequal tails in small samples (Table I); the 1/(2n) convention for zero counts used only in the evaluation. |
| Deng, A., Knoblich, U. & Lu, J. (2018). *Applying the delta method in metric analytics: a practical guide with novel ideas.* KDD 2018; arXiv:1803.06336 | Open (arXiv, v4 HTML) | Fieller's interval for the percent change (eq. 2), with a t quantile and the covariance term; the delta-method interval (eq. 4) as its large-sample limit; a second-order bias correction for the point estimate (§2.2, Algorithm 1). The half-width of eq. 2 agrees with §3.1. Its centre does not: for independent arms, eq. 2 as rendered in the v4 HTML centres the interval at $(R - 1)/(1 - g)$, while solving the §3.1 quadratic gives $(R - 1 + g)/(1 - g)$, with $R = \hat a/\hat b$ and $g = z^2 v_b/\hat b^2$. The simulation below shows the quadratic's centre is the one that keeps nominal coverage. FOE solves the quadratic and does not use eq. 2's closed form. To be checked against the published version before the discrepancy is reported anywhere. |
| Bibliographic records (Crossref, JSTOR listings) | Open | Volume, issue and pages for Fieller (1954) and Zou & Donner (2008); volume and pages for Katz et al. (1978). |

Two conclusions follow. The formulas in §3.1 and §3.3 agree with these sources. §3.3 has changed:
log-scale MOVER cannot handle a zero count, so the zero case is now an open option instead of an
assumed fallback.

AI-generated summaries were used only to find sources. Nothing in this note rests on them: each
claim above was checked in the source itself.

### Simulation cross-check: low counts and skewed revenue

Nominal 95%, two-sided, normal quantile, 50,000 replications per row, equal arms. "Fieller" is the
§3.1 quadratic. An independently written closed form of Fieller's interval agreed with it to within
$10^{-13}$ in every replication. "No +g" is Fieller with the centre $(R - 1)/(1 - g)$. Delta is the
untransformed delta-method interval for the ratio. The rare unbounded Fieller sets (1.1% of
replications in the second row, none elsewhere) count as covering the true lift.

| Scenario | True lift | Mean $g$ | Delta | Fieller | No +g |
|---|---|---|---|---|---|
| Normal means, n = 30, CV 0.8 | +10% | 0.088 | 94.9% | 94.7% | 94.8% |
| Bernoulli, n = 500, 2% → 2.4% (about 10 conversions per arm) | +20% | 0.426 | 92.5% | 95.9% | 92.8% |
| Bernoulli, n = 5,000, 2% → 2.2% | +10% | 0.038 | 94.8% | 95.0% | 94.7% |
| Log-normal revenue, n = 500, σ = 1.2 | +10% | 0.024 | 94.4% | 95.2% | 94.4% |

At about 10 conversions per arm the delta interval undercovers (92.5%) and Fieller is slightly
conservative (95.9%, tails 2.0% and 2.1%). Dropping the $+g$ term from the centre loses that
advantage (92.8%). Fieller held nominal coverage on log-normal revenue at n = 500, so this run gives
no sign of undercoverage from skewness at that sample size. The normal case at n = 30 is about 0.3
points under nominal for every method, as expected from using the normal quantile with 30 units per
arm. The low-count Bernoulli row and the log-normal row join the calibration grid (§6).

### Source tier per estimator

| Estimator | Tier | Sources checked |
|---|---|---|
| Fieller (§3.1) | 2 | Franz (2007); Deng et al. (2018). Original paywalled. |
| MOVER with Wilson limits (§3.3) | 1 | Zou & Donner (2008), full text. |
| Log-ratio delta (§3.2) | Not met | Zou & Donner (2008) only. Deferred. |

### Open

- [ ] Maintainer: sign off §3.1 and §3.3 at the tiers above, so implementation can start.
- [ ] Find a second open source for the log-ratio interval (§3.2) before it is implemented.
- [ ] Optional: if free online reading (a registered publisher or archive account, or a
      public-library subscription) gives access to Fieller (1954) or Katz et al. (1978), check
      §3.1 or §3.2 against it and move that part to tier 1.
- [ ] Check Deng et al. (2018), eq. 2, against the published version, to settle whether its
      centre omits $+g$ or the HTML rendering does.
- [ ] Choose a primary source for a ratio interval that admits a zero numerator (§3.3, option 1)
      before that follow-up starts. Check open access first.
