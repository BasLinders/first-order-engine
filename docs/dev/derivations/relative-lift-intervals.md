# Relative-lift confidence intervals (roadmap item C1.5)

Status: **awaiting maintainer review.** No implementation starts until the estimators, the
variances and the citations below have been checked against the papers.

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

Source: Fieller (1954), *Some problems in interval estimation*, JRSS B 16(2), 175–185.
*Equation numbers to be filled in at review.*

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

### 3.2 Log-ratio delta interval (alternative)

Source: Katz, Baptista, Azen & Pike (1978), *Obtaining confidence intervals for the risk ratio in
cohort studies*, Biometrics 34(3), 469–474. *Equation numbers to be filled in at review.*

$$
\log \hat R \pm z\,\sqrt{\frac{v_a}{\hat a^2} + \frac{v_b}{\hat b^2} - \frac{2c_{ab}}{\hat a\hat b}},
\qquad\text{then } \theta = \exp(\cdot) - 1.
$$

For binomial arms, $v_j/\hat p_j^2 = (1 - \hat p_j)/(n_j \hat p_j)$. Always bounded and always
above $-1$. Needs $\hat a, \hat b > 0$, so it cannot be used for means that can be zero or negative.
Offered as `ci_relative_method="log_delta"`.

### 3.3 Degenerate counts (zero conversions in an arm)

When an arm is at 0% or 100% conversion, `run_synthesis` already falls back to Newcombe's score
interval for the difference. The matching relative interval is the MOVER construction for a ratio,
built from each arm's Wilson interval: Zou & Donner (2008), *Construction of confidence limits about
effect measures: a general approach*, Statistics in Medicine 27(10), 1693–1702.
*Citation and equation numbers to be verified at review.* The same construction serves
`BoschlooResult`, which uses Newcombe throughout. If review prefers to keep this item small, the
fallback can instead be "no relative interval, flag set" until a follow-up PR.

## 4. Edge cases

| Case | Behavior |
|---|---|
| $\hat p_0 = 0$ | `uplift` stays `None`; relative interval `None`. |
| $\hat p_1 = 0$, $\hat p_0 > 0$ | Fieller collapses to a zero-width interval at −100%, so it is not used here: MOVER fallback (§3.3). |
| Control mean not significantly ≠ 0 ($A \le 0$) | $(-\infty, \infty)$ plus flag. |
| One-sided test | One finite bound, the other infinite. |
| $\varphi \ne 1$ | All variances scaled by $\varphi$. |
| Lin-adjusted means | Fieller with the HC3 covariance of the two fitted arm means ($c_{ab} \ne 0$ in general). |
| Continuous per-visitor means | Same Fieller formula with $v_j = s_j^2/n_j$. Normal quantile, as in the existing continuous intervals. |

## 5. Where it is reported

- New fields `ci_relative: Optional[Tuple[float, float]]` and `ci_relative_method: Optional[str]`
  on `FrequentistResult` and `BoschlooResult`, and the same keys in `run_lin_adjustment`'s output.
- `confidence.py` gets `compute_relative_interval(...)` (Fieller and log-delta) for reuse by the
  continuous engine and the future facades.
- `VizEngine.get_frequentist_forest_plot` documents that `conf_intervals` must be on the same scale
  as `uplifts`, and the README example uses `ci_relative`. The caption stops hard-coding "95%".
- Additive only: no existing field changes meaning, so this is a minor release.

## 6. Validation plan

- **R oracle, Fieller (binomial and means):** invert the Wald test of $H_0\!: \mu_1 - R\mu_0 = 0$
  numerically in R (`uniroot` over $R$). This is a test inversion, independent of FOE's closed-form
  quadratic. Ratio of means also against `mratios::ttestratio` (large-df limit, so the t and normal
  quantiles agree).
- **R oracle, log-delta:** `DescTools::BinomRatioCI(method = "katz.log")`.
- **R oracle, MOVER:** `DescTools::BinomRatioCI` with the Wilson-based method, if available there,
  else `ratesci`. To be confirmed when writing the notebook.
- **Hand-computed cases:** two worked examples in the tests, including one with $A \le 0$.
- **Property tests:** the relative interval excludes 0 exactly when `is_significant` (Fieller,
  independent arms); swapping the arms maps $[L, U]$ to $[1/(1+U) - 1,\ 1/(1+L) - 1]$.
- **Calibration:** the coverage grid of §1, extended to one-sided bounds and $\varphi \ne 1$.
  Tolerance: Monte Carlo error at 200,000 replications (about ±0.1 percentage point).
