# Skewness-corrected score test and intervals at a fixed horizon (roadmap item C1.10)

Status: **implemented 2026-12-15**; decisions in §9. Settled during implementation:

- **Eq. (3), not eq. (2).** FOE finds each limit as the θ where the corrected score of eq. (3)
  equals ±z. Laud's eq. (2), with z in the skewness term, gives the same limits when both arms
  have conversions (notebook 13 checks this), but with an arm at 0% it is not monotone in θ: as θ
  approaches the boundary Ṽ → 0 and the skewness term grows without bound, so it crosses ±z at
  spurious points (for 0/50 against 0/50 it is 6.7 at θ = −10⁻⁴ and 1.4 at −0.01). Eq. (3) stays
  bounded there (the vertex rule of C1.9) and Z(θ) decreases over the whole range.
- **Ratio estimate without cancellation.** Laud's root [−B − √(B² − 4AC)]/(2A) of Appendix A.2 is
  computed as 2C/(−B + √(B² − 4AC)), the same number; the first form loses all digits as θ → 0,
  where the search for a lower limit starts.
- **One-sided `ci_relative`.** The unbounded side is ±∞ as before (not −100% for "less").
- **Sparse cells are strict.** Exact rates do not depend on the NumPy version, so the four cells of
  §4 are strict expected failures.
- **Runtime.** About 130 µs a challenger for both intervals (scalar code with `brentq`); the
  fixed-horizon calibration module takes about 40 s instead of 13 s, as every count pair needs the
  score at the true value.
- **Pre-test planning** (`calculate_fixed_sample_size`, `calculate_power_binomial`, the MDE tables)
  still sizes for the unpooled Wald test; its docstrings now call that a normal approximation of
  the score test. Sizing for the score test is not part of this item.

The fixed-horizon frequentist test (`run_synthesis`) compares conversion rates with a Wald
z-statistic on the unpooled standard error. With unequal arms its null distribution is skewed, the
other way round from the group-sequential pooled z of C1.9: the direction against the smaller arm
rejects too often. `ci_diff` (Wald) and `ci_relative` (Fieller with the same variances) invert the
same statistic and miss on the same side. This note replaces the test with the skewness-corrected
asymptotic score statistic that C1.9 introduced (Laud 2017), and both intervals with the intervals
that invert it (Laud 2017, Appendix A.1 and A.2). The intervals of `BoschlooEngine` (Newcombe,
MOVER), also part of C1.10 in the roadmap, are left out of this step (decision 6).

## 1. Audit

### 1.1 What the engine computes

Per challenger (group 1) against the control (group 0), α Šidák-adjusted over the challengers:

- **Test:** z = (p̂₁ − p̂₀) / SE with SE = √(φ(p̂₁(1 − p̂₁)/n₁ + p̂₀(1 − p̂₀)/n₀)), φ the
  `reduction_factor` (default 1).
- **`ci_diff`:** d ± z·SE, one bound for one-sided tests.
- **`ci_relative`:** Fieller's interval for p₁/p₀ − 1 with the same φ-scaled arm variances (C1.5),
  so it excludes 0 exactly when the test rejects.
- **Fallback:** both arms at 0% or 100% (SE = 0): pooled SE for the test, Newcombe's interval for
  `ci_diff`, MOVER with Wilson limits for `ci_relative`, a `warning` and `insufficient_variance`.

### 1.2 Findings

From the C1.3 calibration suite (`tests/calibration/test_fixed_horizon.py`, exact rates; the
[calibration note](../design/calibration-gate.md) §6.4). One challenger, nominal 5%:

| Design | Expected conversions in the smaller arm | "Less" (challenger smaller) | Two-sided |
|---|---|---|---|
| 1%, 1,000 : 250 | 2.5 | 12.4% | 10.2% |
| 5%, 1,000 : 250 | 12.5 | 7.4% | 5.8% |
| 1%, 5,000 : 1,250 | 12.5 | 7.4% | 5.7% |
| 1%, 20,000 : 5,000 | 50 | 6.1% | 5.2% |

149 cells are strict expected failures pointing to this item (false positives and interval tails
with unequal arms). `sparse_conversions` does not cover them: at 12.5 and 50 expected conversions
almost no outcome carries it.

## 2. Hypothesis

The Wald statistic standardizes by the variance estimated at the observed rates, which is
correlated with the difference itself when the arms differ in size; its distribution is skewed and
its variance misstated under the null. A score statistic standardizes by the variance under the
hypothesis (restricted estimates), and the skewness correction removes the remaining asymmetry
(Laud 2017, §2.1). At θ = 0 this is exactly the C1.9 statistic, which already passes all 432
two-sample group-sequential cells.

## 3. Method

Notation: group 1 is the challenger, group 2 (Laud's index; FOE's control) the control;
x₁/n₁, x₂/n₂ the counts, N = n₁ + n₂, X = x₁ + x₂.

### 3.1 Test

Z = `two_sample_score_z(x₁, n₁, x₂, n₂)` (C1.9; Laud eq. (3) at θ₀ = 0, Appendix A.5), with the
p-value from the standard normal: sf(Z) for "greater", cdf(Z) for "less", 2·sf(|Z|) two-sided.

### 3.2 `ci_diff` (Laud, Appendix A.1, rate difference)

For θ = p₁ − p₂: S(θ) = p̂₁ − p̂₂ − θ; the restricted estimates p̃₂ from the cubic
A p̃₂³ + B p̃₂² + C p̃₂ + D = 0 with A = N, B = (n₁ + 2n₂)θ − N − X,
C = (n₂θ − N − 2x₂)θ + X, D = x₂θ(1 − θ), solved in closed form (trigonometric root, input to
arccos clipped to [−1, 1]; p̃₂ = −B/(3A) when u = 0), and p̃₁ = p̃₂ + θ;
Ṽ = [p̃₁(1 − p̃₁)/n₁ + p̃₂(1 − p̃₂)/n₂]·N/(N − 1);
μ̃₃ = p̃₁(1 − p̃₁)(1 − 2p̃₁)/n₁² − p̃₂(1 − p̃₂)(1 − 2p̃₂)/n₂².

Z(θ) is the corrected score of eq. (3) with these (`corrected_score`). The limits solve
Z(θ) = +z (lower) and Z(θ) = −z (upper), z = Φ⁻¹(1 − α/2) two-sided and Φ⁻¹(1 − α) for the one
bound of a one-sided interval, by a bracketing root search on (−1, d] and [d, 1).

### 3.3 `ci_relative` (Laud, Appendix A.2, rate ratio)

For θ = p₁/p₂: S(θ) = p̂₁ − p̂₂θ; p̃₂ = [−B − √(B² − 4AC)]/(2A) with A = Nθ,
B = −(n₁θ + x₁ + n₂ + x₂θ), C = X, and p̃₁ = p̃₂θ;
Ṽ = [p̃₁(1 − p̃₁)/n₁ + θ²p̃₂(1 − p̃₂)/n₂]·N/(N − 1);
μ̃₃ = p̃₁(1 − p̃₁)(1 − 2p̃₁)/n₁² − θ³p̃₂(1 − p̃₂)(1 − 2p̃₂)/n₂².

The limits solve Z(θ) = ±z as above, searched on log θ; `ci_relative` = (θ_L − 1, θ_U − 1). With
no challenger conversions the lower limit is θ = 0 (−100%).

### 3.4 Consistency with the test

At θ = 0 (difference) and θ = 1 (ratio) the restricted estimate is the pooled rate X/N, S is
p̂₁ − p̂₂, and Z(θ) is the test's Z. Z(θ) decreases in θ, so each interval excludes the null value
exactly when the test rejects, at the same α and direction. Checked on 20,000 random tables
(n 5–5,000, rates 0.1–50%): no disagreement for either interval; Z(0) equals the C1.9 statistic to
4·10⁻¹¹; Z(θ) monotone on a 400-point grid for 300 tables. This keeps the C1.5 property that
`ci_relative` excludes 0 exactly when the result is significant.

### 3.5 Reduction factor φ

Laud has no design-effect factor. FOE scales the variance by φ and keeps the standardized skewness
μ̃₃/Ṽ^{3/2}: Ṽ → φṼ and μ̃₃ → φ^{3/2}μ̃₃ in eq. (3), for the test and both intervals. With φ = 1
nothing changes. This is FOE's own choice, not from a source (decision 3).

## 4. Edge cases

- **Both arms at 0% or 100%.** At θ = 0 the pooled rate is 0 or 1, Ṽ = 0 and Z = 0 (p = 1). The
  intervals stay defined: away from the null the restricted estimates are not degenerate. Opposite
  arms (0% against 100%) give a pooled rate strictly between 0 and 1 and a significant Z. The
  fallback branch (pooled SE, Newcombe, MOVER) is no longer needed (decision 5).
- **No control conversions.** `uplift` is undefined, so `ci_relative` stays `None` (the ratio's
  upper limit is unbounded); `ci_diff` is defined.
- **No challenger conversions, control > 0.** `ci_relative` becomes (−100%, upper limit), today
  `None` with `relative_interval_undefined` (decision 5).
- **Unbounded ratio.** Fieller's interval is (−∞, ∞) when the control rate is too imprecise; the
  score interval is bounded whenever the control has a conversion, so
  `relative_interval_unbounded` is no longer raised by `run_synthesis`.
- **Root search.** Brackets (−1, d], [d, 1) for the difference and a log-scale bracket for the
  ratio; the limits are at the bracket ends when the target is not crossed (only at 0% or 100%).
- **Sparse counts (residual).** With few expected conversions in the smaller arm the rates move one
  count at a time and the tails swing around α, in both directions: on the grid of §5 only designs
  with 2–2.5 expected conversions stay over the band (up to 5.77% at 5%). `sparse_conversions`
  (fewer than 5 conversions or non-conversions in an arm) stays; these cells are strict expected
  failures pointing to this note.

## 5. Evidence

Exact rates by enumerating both arms' counts (binomial mass below 10⁻¹⁰ per arm dropped), held to
the band of a 20,000-replicate cell (5.62% at 5%, 2.94% at 2.5%) as in the calibration suite.
Grid: base rate 1%, 5%, 20%; control visitors 200, 1,000, 5,000, 20,000; challenger : control
1 : 4, 1 : 1, 4 : 1; one challenger; true lift 0, 10%, 30% for the intervals. The score
intervals are a vectorized prototype that reproduces Laud's Table 2; `foe.stats.score` matches it to
10⁻¹¹ on 3,000 random tables, and the calibration suite recomputes these rates with the engine (§7).

**False positives** (lift 0; two-sided, "greater" and "less" at a nominal 5%):

| Split | Cells × directions | Wald over the band (max) | Corrected score over the band (max) |
|---|---|---|---|
| 1 : 1 | 36 × 3 | 2 (5.85%) | 0 (5.08%) |
| 1 : 4 and 4 : 1 | 72 × 3 | 24 (19.6%) | 2 (5.70%) |

The two remaining cells have 2.5 expected conversions in the smaller arm ("less": 1%,
1,000 : 250, 5.70%; 5%, 200 : 50, 5.67%), where nearly every outcome raises `sparse_conversions`.

| Design | Expected conversions in the smaller arm | Wald: less / greater / two-sided | Corrected: less / greater / two-sided |
|---|---|---|---|
| 1%, 1,000 : 250 | 2.5 | 12.42 / 1.73 / 10.16% | 5.70 / 5.33 / 4.11% |
| 5%, 1,000 : 250 | 12.5 | 7.43 / 3.39 / 5.78% | 4.96 / 5.02 / 5.02% |
| 1%, 5,000 : 1,250 | 12.5 | 7.40 / 3.30 / 5.69% | 4.97 / 5.06 / 4.79% |
| 1%, 20,000 : 5,000 | 50 | 6.13 / 4.06 / 5.20% | 4.98 / 5.02 / 4.98% |
| 5%, 1,000 : 1,000 | 50 | 5.02 / 5.02 / 5.09% | 4.98 / 4.98 / 4.99% |

**Interval tails** (108 designs × lifts 0, 10%, 30%; the larger tail per design; two-sided against
2.5% a tail, one-sided against 5%):

| Interval | Two-sided over the band (max) | One-sided over the band (max) |
|---|---|---|
| `ci_diff`, Wald (today) | 47 (23.8%) | 48 (37.9%) |
| `ci_diff`, score (A.1) | 0 (2.78%) | 4 (5.77%), all at 2–2.5 expected conversions |
| `ci_relative`, score (A.2) | 0 (2.75%) | 2 (5.70%), at 2.5 expected conversions |

**Small samples** (Boschloo's grid: control 20, 50, 100 visitors; 1 : 4, 1 : 1, 4 : 1; base rates
5%, 20%, 50%; lifts 0, 10%, 30%): the score intervals' tails swing around α where at most about
10 expected conversions are in the smaller arm, up to 6.26% one-sided and 2.98% two-sided; Newcombe
and MOVER reach 9.89% and 4.17% on the same grid (decision 6).

## 6. Output changes

- `p_value`, `is_significant`: from the corrected score.
- `ci_diff`: the score interval of §3.2; `ci_relative`: §3.3; `ci_relative_method`: `"scas"` (new
  value of the existing string field).
- `standard_error`: unchanged, the unpooled SE of the difference (descriptive; the test no longer
  divides by it). Its description says so (decision 4).
- `warning` for both arms at 0% or 100% reworded; `insufficient_variance` still raised there.
- No new field or flag code. `compute_score_intervals` (in `foe.frequentist.confidence`) is not
  exported, so the release adds no public name. Changelog: a `fixed` fragment
  (`changes/fixed-horizon-score-test.fixed.md`).
- Unchanged: `run_lin_adjustment` (Fieller with the regression covariance), `BoschlooEngine`
  (Newcombe, MOVER; decision 6), `compute_relative_interval`, `compute_interval_difference` and
  `run_ztest`, which stay public.

## 7. Validation

- **Unit tests** (`tests/test_score_intervals.py`): the six SCAS intervals of Laud's Table 2;
  Z(0) and Z(1) equal the test statistic; interval–test agreement on 400 random tables; swapping
  arms mirrors the limits; Z decreasing in θ; zero counts; φ; `run_synthesis`'s p-value and both
  intervals for all three alternatives, a table where the Wald test rejected and the score test
  does not, and Šidák. The older `run_synthesis` tests that asserted Fieller, MOVER and the
  fallback now assert the score behaviour.
- **R check, notebook 13 (base R only, 732 checks, about 6 s):** the restricted estimates by
  `optimize` on the likelihood, eq. (3) by `uniroot` at each θ and the limits by `uniroot` over θ,
  against `run_synthesis` to 10⁻⁷ relative for 11 designs (zero counts, both arms at 0% or 100%,
  1 : 4 and 4 : 1, three challengers), three alternatives and φ = 1, 0.6, 1.7; eq. (2) against FOE
  where no arm is at 0%; Laud's Table 2.
- **R check, notebook 11:** the fixed-horizon section recomputes the exact rates with the score
  test in R (restricted estimates by bisection on the likelihood, Laud's own root of eq. (3)).
  Notebooks 01 and 08 check the Wald and Fieller primitives directly, as `run_synthesis` no longer
  uses them; notebook 05's text says the planning formulas size for the Wald approximation.
- **Calibration** (`tests/calibration/test_fixed_horizon.py`): the cells reproduce the score test
  and read an interval's miss from the score at the true value (Z decreases in θ), with no root
  search; checked against `run_synthesis` at sampled outcomes and the corners. 866 pass; 4 strict
  expected failures (§4), against 152 before.

## 8. Sources

| Source | Used for | Access | Tier |
|---|---|---|---|
| Laud (2017), *Equal-tailed confidence intervals for comparison of rates*, Pharmaceutical Statistics 16(5):334–348, doi:10.1002/pst.1813 | Eq. (2), (3); Appendix A.1 (difference: S, Ṽ, μ̃₃, the cubic and its closed form), A.2 (ratio: S, Ṽ, μ̃₃, the quadratic), A.5; Table 2 (worked intervals) | Open: accepted manuscript, White Rose Research Online (eprint 116496) | 1 |
| Laud (2018), *Corrigendum*, Pharmaceutical Statistics 17(3):290–293, doi:10.1002/pst.1855 | Only the odds-ratio method changed; difference and ratio as published | Open: White Rose (eprint 132569) | 1 |
| Miettinen & Nurminen (1985), Statistics in Medicine 4:213–226 | The score functions and restricted estimates Laud reproduces | Paywalled; not checked | Attribution only |
| Gart & Nam (1988, 1990) | Origin of the skewness corrections for the ratio and difference | Paywalled; not checked | Attribution only |

## 9. Decisions

1. **Test.** The C1.9 corrected score (`two_sample_score_z`) for `run_synthesis`'s p-value, at
   every sample size. Alternative: the Wald z above some count and the score below it, which makes
   results jump at the cutoff.
2. **Intervals.** Laud's score intervals for the difference (A.1) and the ratio (A.2), with
   N/(N − 1) as in C1.9 decision 2, found by a bracketing root search in `foe/stats`. They invert
   the test, so `ci_diff` and `ci_relative` exclude the null exactly when `is_significant` is true
   (§3.4). Alternative: Wald and Fieller kept with the new test, which breaks that agreement.
3. **φ.** Variance scaled by φ, standardized skewness kept (§3.5). Alternative: no skewness
   correction when φ ≠ 1.
4. **`standard_error`.** Stays the unpooled SE of the difference, described as descriptive.
   Alternative: Ṽ^½ at θ = 0, which changes the field's meaning, allowed only in a major release.
5. **Edge cases.** The 0%/100% fallback branch goes; `insufficient_variance` and a reworded
   `warning` stay for both arms at 0% or 100%. `ci_relative` is reported when the challenger has
   no conversions (lower limit −100%).
6. **Boschloo's intervals.** Unchanged in this step. At Boschloo's sample sizes the score
   intervals cut the interval tails over the band from 57 to 1 of 162 two-sided cells and from 44
   to 18 of 324 one-sided cells (control 20/50/100 visitors), but they swing around α where
   Newcombe was conservative (equal arms at 2.5 expected conversions: 5.96% against 2.94%), and they
   still disagree with Boschloo's exact test. Whether Boschloo's interval should come from its own
   test stays the open C1.10 question, in a later step.
7. **Runtime.** A root search per limit, about 130 µs a challenger; no fast path.
8. **Release.** A `fixed` fragment in minor release 3.1.0, together with the unreleased C1.9 fix
   and the mSPRT conclusion rewording (text may change only in a minor release, `docs/stability.md`).
   Alternative: a patch release (3.0.1) without the rewording.
