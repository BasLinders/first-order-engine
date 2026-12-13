# Skewness-corrected score statistic for conversion rates (roadmap item C1.9)

Status: **implemented 2026-12-13**; decisions in §9. Settled during implementation:

- The look model has no `risk_flags`; the trajectory does. `sparse_conversions` is set on the
  trajectory when its last look is sparse (§6, decision 4).
- The one-sample residual is wider than first measured. Exact rates (§5) show that with few
  expected conversions the one-sample rate swings around α in both directions as the sample size
  changes: right on average, but above α at some sample sizes (§4). The claim for one-sample tests
  is stated per band of expected conversions, not as "at most α".

The group-sequential test (`GSDEngine`) compares conversion rates with a z-statistic whose null
distribution is skewed whenever the binomial rates are far from 50% and the sample sizes are
small or, for two samples, unequal. The boundaries assume a normal statistic, so one tail
rejects too often and the other too rarely. This note replaces the statistic with the
skewness-corrected asymptotic score statistic of Laud (2017), which goes back to Gart & Nam
(1990). The boundaries (C1.8) stay as they are.

## 1. Audit

### 1.1 What the engine computes

At each look, with cumulative counts:

- **Two samples:** the pooled z, (p̂₁ − p̂₀) / √(p̄(1 − p̄)(1/n₁ + 1/n₀)), with p̄ the pooled rate
  (`calculate_gsd_z_score_vectorized`).
- **One sample:** (p̂ − p₀) / √(p₀(1 − p₀)/n), with p₀ = `baseline_cr`.

The status compares |z| (two-sided), z ("greater") or −z ("less") with the look's boundary.

### 1.2 Findings

All rates are false-positive rates under the null at a nominal 5%, from the C1.3 calibration
suite (`tests/calibration/test_gsd.py`, 20,000 trajectories per cell, one look a day; see the
[calibration note](../design/calibration-gate.md) §5).

| Design | Equal arms | Challenger : control 1 : 4 |
|---|---|---|
| Two-sample, two-sided | ≤ 5.3% | up to 6.0% (small counts, three challengers) |
| Two-sample, "greater" | ≤ 5.3% | up to 12.4% (Pocock-type, three challengers); 9.2% with one |
| Two-sample, "less" | ≤ 5.3% | down to 0% |
| One-sample, "greater" (not in the C1.3 grid yet) | — | up to 11.4% (1% baseline, 20 visitors a day, Pocock-type) |

The boundaries are not the cause: boundaries computed independently in base R by nested
quadrature equal FOE's to four decimals. The statistic is. Exact null probabilities at a single
look, by summing binomial probabilities over every outcome (no simulation):

| Two samples, 1% base rate, 1,400 : 5,600 | Nominal | "greater" | "less" |
|---|---|---|---|
| Pooled z (today) | 1.67% | 2.005% | 1.19% |
| Pooled z (today) | 5% | 5.55% | 4.48% |

Three changes that keep the statistic were tried and do not fix it (calibration note §5.3): a
minimum number of expected conversions before the first look, the unpooled z (which moves the
excess to "less") and an arcsine transform.

The fixed-horizon frequentist engine uses the unpooled (Wald) standard error, whose skew runs the
other way (too many rejections for "less" with a small challenger arm). That engine is measured in
its own C1.3 slice and is not changed here (decision 5).

## 2. Hypothesis

H₀: p₁ = p₀ (two samples) or p = p₀ (one sample), against the two-sided alternative or a one-sided
one (`alternative`). Only the test of θ₀ = 0 (two samples) or θ₀ = p₀ (one sample) is needed; no
interval is computed.

## 3. Statistic

### 3.1 General form

Laud (2017), eq. (2) and (3), following Gart & Nam (1990): with a contrast S(θ), its variance Ṽ and
third central moment μ̃₃, both evaluated at the null value θ₀, the skewness-corrected score Z
solves

  Z = S(θ₀) / Ṽ^½ − (Z² − 1) μ̃₃ / (6 Ṽ^{3/2})                                          (Laud eq. 3)

Laud's Appendix A.5 writes it as the quadratic A Z² + B Z + C = 0 with

  A = μ̃₃ / (6Ṽ),  B = Ṽ^½,  C = −[S(θ₀) + μ̃₃ / (6Ṽ)],

and takes the root Z = (−B + √(B² − 4AC)) / (2A). FOE computes the same root in the form

  Z = −2C / (B + √(B² − 4AC)),

which is algebraically equal (multiply numerator and denominator by B + √(B² − 4AC)), has no
cancellation when A is small, and gives Z = S(θ₀)/Ṽ^½ when A = 0.

Z depends on the right-hand Z (not on the uncorrected z). Two simpler first-order forms that put
the uncorrected z on the right, or shift the critical value instead, were tried in simulation:
the first overcorrects (one-sided rates of 0.01% to 3.9% in the failing cells) and the second
fails when a boundary is infinite. Neither is used.

### 3.2 Two samples (Laud, Appendix A.1, rate difference)

S(θ) = p̂₁ − p̂₂ − θ, with the restricted maximum likelihood estimates p̃₁, p̃₂ under p̃₁ − p̃₂ = θ:

  Ṽ = [p̃₁(1 − p̃₁)/n₁ + p̃₂(1 − p̃₂)/n₂] · N/(N − 1)
  μ̃₃ = p̃₁(1 − p̃₁)(1 − 2p̃₁)/n₁² − p̃₂(1 − p̃₂)(1 − 2p̃₂)/n₂²

At θ₀ = 0, Laud's cubic for p̃₂ (Appendix A.1, with D = 0) factors as p̃₂(N p̃₂² − (N + X) p̃₂ + X) = 0,
whose root in (0, 1) is the pooled rate p̄ = X/N. So, with p̄ the pooled rate and N = n₁ + n₂:

  S = p̂₁ − p̂₂,  Ṽ = p̄(1 − p̄)(1/n₁ + 1/n₂) · N/(N − 1),  μ̃₃ = p̄(1 − p̄)(1 − 2p̄)(1/n₁² − 1/n₂²).

μ̃₃ is zero for equal arms (and for p̄ = ½), so the correction then vanishes and only the factor
N/(N − 1) remains (decision 2). In FOE, arm 1 is the challenger and arm 2 the control.

### 3.3 One sample (Laud, Appendix A.4, single binomial rate)

With θ₀ = p₀ known, no restricted estimate is needed:

  S = p̂ − p₀,  Ṽ = p₀(1 − p₀)/n,  μ̃₃ = p₀(1 − p₀)(1 − 2p₀)/n².

Laud gives closed-form interval limits for this case; the test needs only the root of §3.1.

### 3.4 Group-sequential use

The boundaries of C1.8 assume a statistic that is normal with independent increments. The corrected
Z is a smooth, increasing function of the score at each look, so its joint distribution across
looks is still approximately that of the uncorrected score; what changes is the marginal
skewness, which is what the correction targets. This is an approximation, not a derived result:
the evidence is the calibration suite (§5), not a theorem.

## 4. Edge cases

- **Ṽ = 0** (pooled rate 0 or 1, or n = 0): Z = 0, as today (no rejection).
- **A = 0** (equal arms, pooled rate ½, or one-sample p₀ = ½): Z = S/Ṽ^½, by the form of §3.1.
- **B² − 4AC < 0**: no real root. This needs a very large score against the direction of the
  skew. It did not occur at any simulated look of the 432 two-sample cells. FOE then uses the
  vertex, Z = −B/(2A), the value of Z closest to a solution; the case gets a unit test.
- **N = 1**: N/(N − 1) is undefined; a two-sample look needs both arms non-empty, so N ≥ 2.
- **Whole-number counts, one sample (residual).** One arm's count moves one conversion at a
  time, so the rejection region jumps as the sample size grows and the false-positive rate swings
  around α. The correction removes the bias (the rate averages α), not the swing. The swing
  shrinks with E, the conversions expected under the null over the whole test: exact peaks of
  6.6% for E 10–40, 6.0% for 40–100, 5.5% for 100–300 and 5.3% for 300–1,000, and higher below
  E = 10 (§5). Both directions are affected. In the calibration suite six "less" cells with 20
  visitors a day sit near or above the tolerance; at 200,000 replicates 5.94% (1% baseline, 14
  days, O'Brien–Fleming-type) and 5.77% (20% baseline, 14 days, O'Brien–Fleming-type) exceed it,
  and 5.42%, 5.39%, 5.34% and 5.20% sit below it. A minimum expected count before the first look
  (outcome-free, since p₀ is known) does not fix it: at 5 expected conversions one cell drops to 0%
  and another stays at 6.0%. Only an exact test keeps the rate at or below α at every sample size
  (decision 1). Decision 4.
- **Two samples.** The sum of two binomial lattices is finer, and all 432 simulated cells pass,
  but the same swing is likely present at a smaller amplitude. Exact two-sample group-sequential
  rates were not computed (they need the joint count of both arms carried look to look).

## 5. Evidence

Simulated with the statistic of §3, the engine's boundaries (cached per design as in the
calibration suite) and fresh seeds.

**Two samples, the full C1.3 grid** (432 cells: base rates 1/5/20%; 20, 200, 2,000 control
visitors a day; 14 and 56 looks; both spending functions; two-sided, greater, less; 1 : 1 and 1 : 4;
1 and 3 challengers):

| Split | Alternative | Min | Mean | Max |
|---|---|---|---|---|
| 1 : 1 | two-sided | 0.11% | 4.32% | 5.27% |
| 1 : 1 | greater | 0.22% | 4.38% | 5.18% |
| 1 : 1 | less | 0.22% | 4.41% | 5.31% |
| 1 : 4 | two-sided | 0.19% | 4.18% | 5.29% |
| 1 : 4 | greater | 0.53% | 4.41% | 5.29% |
| 1 : 4 | less | 0.00% | 4.15% | 5.48% |

No cell exceeds the tolerance (5.62%); today 41 do. The 1 : 4 cells now match the equal-split cells.

**Exact, one look**, by enumerating every outcome (Python; base R reproduces the pooled column of
the first two rows to the digits shown, and checks the rest in notebook 10):

| Two samples | Nominal | Pooled z: greater / less / two-sided | Corrected: greater / less / two-sided |
|---|---|---|---|
| 1%, 1,400 : 5,600 | 1.67% | 2.005 / 1.191 / 1.662 | 1.691 / 1.637 / 1.627 |
| 1%, 1,400 : 5,600 | 5% | 5.547 / 4.481 / 4.873 | 4.980 / 5.019 / 4.802 |
| 5%, 280 : 1,120 | 1.67% | 2.123 / 1.189 / 1.598 | 1.626 / 1.622 / 1.685 |
| 5%, 70 : 280 | 5% | 5.808 / 4.068 / 4.797 | 4.858 / 5.179 / 4.680 |
| 20%, 350 : 1,400 | 1.67% | 1.792 / 1.530 / 1.655 | 1.659 / 1.661 / 1.646 |
| 5%, 1,400 : 1,400 | 5% | 4.991 / 4.991 / 5.041 | 4.991 / 4.991 / 5.041 |

**One sample, simulated** (72 cells: base rates 1/5/20%; 20, 200, 2,000 visitors a day; 14 and
56 looks; both spending functions; greater and less): today 20 cells exceed the tolerance, up to
11.4%. Corrected, only cells with 20 visitors a day and "less" stay near or above it (§4); the
largest "greater" rate is 5.24%. The calibration suite adds two-sided one-sample cells (108 in all).

**One sample, exact.** With one arm the rate is computed exactly by carrying the distribution of
the cumulative count from look to look. Four equal looks, nominal 5% one-sided; baselines 1%, 5%
and 20%, both spending functions, both directions, and 20 look sizes per band of E (the
conversions expected under the null over the whole test), spread evenly on a log scale. Over the
12 designs of each band:

| E | Corrected: lowest mean | highest mean | highest single size | Uncorrected "greater": mean |
|---|---|---|---|---|
| 10–40 | 4.76% | 5.19% | 6.62% | 5.48–6.63% |
| 40–100 | 4.80% | 5.18% | 6.03% | 5.31–5.95% |
| 100–300 | 4.88% | 5.12% | 5.54% | 5.24–5.54% |
| 300–1,000 | 4.98% | 5.03% | 5.26% | 5.10–5.27% |

The corrected rate averages α; the uncorrected "greater" rate is too high on average in every
band (and its "less" rate too low). The single-size peaks are the swing of §4. One case from
notebook 10's first draft: 1% baseline, 500 visitors per look, O'Brien–Fleming-type, "greater":
5.57% exactly.

**Worked cases** (hand-checkable, for the unit tests and the R check):

| Case | p̄ | Ṽ | μ̃₃ | Uncorrected z (with N/(N − 1)) | Corrected Z |
|---|---|---|---|---|---|
| 8/70 against 14/280 | 0.062857 | 0.00105491 | 9.85·10⁻⁶ | 1.979279 | 1.861178 |
| 35/1,400 against 112/5,600 | 0.021 | 1.836·10⁻⁵ | 1.0·10⁻⁸ | 1.166936 | 1.160036 |
| 50/1,000 against 50/1,000 | 0.05 | 9.505·10⁻⁵ | 0 | 0 | 0 |
| One sample, 6/200 against p₀ = 0.01 | — | 4.95·10⁻⁵ | — | 2.842676 | 2.329083 |

## 6. Output changes

- `GroupSequentialLook.z_score`: the corrected Z of §3 (same field, new values). Its description
  says so. With equal arms the value changes only by the factor √((N − 1)/N) (decision 2).
- `status`: decided on the corrected Z with the same boundaries.
- `risk_flags`: `sparse_conversions` when, at the trajectory's last look, an arm has fewer than 5
  conversions or 5 non-conversions (decision 4). Looks carry no flags of their own.
- No new field. Changelog: a `fixed` fragment ("one-sided group-sequential tests with unequal arms,
  and one-sample tests, overstated significance; re-run them").

## 7. Validation

- **Unit tests** (`tests/test_score_statistic.py`): the worked cases of §5; A = 0 gives the
  uncorrected score; the vertex fallback; Ṽ = 0 gives 0; symmetry (swapping arms gives −Z); the
  engine's `z_score` is the corrected score in both designs; the flag.
- **R check, notebook 10** (base R only): eq. (3) solved directly with `uniroot` (not the
  quadratic) and the restricted estimate by `optimize`, against FOE to 1e-9 for the worked cases
  and a grid of counts; exact one-look false-positive rates by enumerating binomial outcomes, with
  the statistic by Newton iteration, against FOE's statistic to 1e-9; four-look two-sample
  group-sequential rates with boundaries by nested quadrature and `rbinom` paths; four-look
  one-sample rates computed exactly in R (`dbinom`, `convolve`, R's boundaries) and by FOE, equal to
  1e-9, with the band claims of §5 (mean within 0.25 points of α, the peaks, the uncorrected bias).
- **Calibration** (`tests/calibration/test_gsd.py`): the expected-failure lists of the two-sample
  cells removed (all 432 pass); 108 one-sample cells added (base rate, visitors, days, spending
  function, alternative). The six cells of §4 are non-strict expected failures (`SMALL_ONE_SAMPLE`).

## 8. Sources

| Source | Used for | Access | Tier |
|---|---|---|---|
| Laud (2017), *Equal-tailed confidence intervals for comparison of rates*, Pharmaceutical Statistics 16(5):334–348, doi:10.1002/pst.1813 | Eq. (2), (3); Appendix A.1 (rate difference: S, Ṽ with N/(N − 1), μ̃₃, the restricted-MLE cubic), A.4 (single rate), A.5 (the quadratic for a test) | Open: accepted manuscript, White Rose Research Online (eprint 116496) | 1 |
| Laud (2018), *Corrigendum*, Pharmaceutical Statistics 17(3):290–293, doi:10.1002/pst.1855 | Checks that only the odds-ratio method changed; rate difference and single rate are as published | Open: White Rose (eprint 132569) | 1 |
| Gart & Nam (1990), *Approximate interval estimation of the difference in binomial parameters: correction for skewness and extension to multiple tables*, Biometrics 46:637–643 | Origin of the skewness correction for the rate difference; Laud states his correction is equivalent to theirs | Paywalled; not checked | Attribution only |
| Miettinen & Nurminen (1985), *Comparative analysis of two rates*, Statistics in Medicine 4:213–226 | The score statistic and restricted estimates that Laud reproduces | Paywalled; not checked | Attribution only |

Everything FOE implements is in Laud (2017), read in the accepted manuscript; the equation and
appendix numbers above are the manuscript's. The published version's page layout was not checked.
The reduction to the pooled rate at θ₀ = 0 (§3.2) is derived here from Laud's cubic and can be
checked by hand.

## 9. Decisions

1. **Statistic.** The skewness-corrected score of §3 for both the two-sample and the one-sample
   group-sequential test, with the C1.8 boundaries unchanged. It fixes every two-sample cell and
   removes the one-sample bias, leaving the whole-number swing of §4, and is a closed form per
   look. Alternative: an exact test
   (conditional on the total conversions, or unconditional), which needs its own boundary
   computation for every design and sources not yet read.
2. **The factor N/(N − 1).** Included, as in Laud (2017): an unbiased variance estimate, very
   slightly more conservative. With equal arms every z-score shrinks by √((N − 1)/N), 0.05% at
   N = 1,000. Alternative: leave it out, as Gart & Nam do, so equal-arm results stay unchanged.
3. **Field.** `z_score` reports the corrected Z, described in the field description and the
   docstring, so `z_score` compared with `z_bound` always gives `status`. Alternative: keep
   `z_score` uncorrected and add a field for the corrected statistic.
4. **Small counts.** Group-sequential trajectories, both designs, raise `sparse_conversions` (the
   A1 rule: fewer than 5 conversions or non-conversions in an arm) when the last look is sparse;
   looks have no flag field. The residual one-sample calibration cells of §4 are non-strict
   expected failures pointing to this note. Alternative: no flag; the limit documented only.
5. **Scope.** The group-sequential engine only. The fixed-horizon frequentist engine (unpooled SE,
   opposite skew) is measured in its C1.3 slice and gets its own item if it fails; the mSPRT stays
   as it is. Alternative: change the fixed-horizon z-test in the same PR.
6. **Release.** A `fixed` change in the next minor release; the fragment tells callers of
   one-sided group-sequential tests with unequal arms, and of one-sample tests, to re-run them.
   Alternative: a patch release right after the fix.
