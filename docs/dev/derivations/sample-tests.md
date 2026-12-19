# Tests on one sample and on paired samples (roadmap item C8.1)

Status: **implemented 2026-12-19**; decisions in §10. Settled during implementation:

- **Primitives.** `foe.stats.distributions` gains Student's t (`t`) and the binomial (`binom`),
  both from the regularized incomplete beta function and its inverse. `foe/stats/sample_tests.py`
  holds the statistics, the tails and the limits. Every limit is found by the outward search of
  C1.10 and Brent's method, except the exact limits, which are Beta quantiles. The corrected score
  Z and Tango's Z fall monotonically in the null value on every grid of the unit tests, so the
  search finds the one crossing. Tango's statistic also has an array form, for the enumerations.
- **Paired exact and mid-p report Tango's interval.** Neither test has an interval of its own
  for λ ≠ 0, so the result reports Tango's interval with `diagnostics["interval_method"] =
  "tango"`. Near the boundary of significance it can disagree with their p-value. b = c = 0 gives
  p = 1 for both.
- **Means.** `method` is `"auto"` or `"t"`. `diagnostics["reason"]` says why a sample took the
  t-test: `caller`, `negative values`, `null value not positive`, `check` or `summaries`. Zeros
  make the per-visitor construction (`unit` `per_visitor`); without zeros it is
  `per_transaction`. There is no unit argument. The lognormal test's `statistic` is log of the
  estimate minus log μ₀; for exact and mid-p it is None.
- **Settings.** The null value is a result field, not part of `AnalysisSettings`. The settings
  echo the input hash, α, the alternative, and, for the lognormal test, the draws, the seed and
  the unit. Values are hashed sorted. The 2 × 2 table, the two 0/1 columns and the counts hash
  the same.
- **Worked cases.** NIST §7.2.2 runs with `method="t"`: the ten wafer counts pass the lognormal
  check, so the default would take the lognormal test (p = 0.075 against the t-test's 0.108).
  NIST prints three values that differ from the exact ones, and the cases check the exact ones:
    - §1.3.5.2 prints T = 2611.284; the file gives 2611.2857 and the printed summaries 2611.262,
      so T is not checked;
    - §7.2.4.1 prints an upper limit of 0.401029 (exact 0.4010281) and gives the interval rounded
      as (0.071, 0.400).
  Fagerland et al.'s Table 6 is checked for the three tests FOE has: asymptotic McNemar, exact
  conditional and mid-p. The continuity-corrected test is not implemented.
- **Calibration slice** (`tests/calibration/test_sample_tests.py`, about 35 s on 4 processes).
  The enumerations of §4.1–§4.2 are exact checks. The per-tail means of the corrected score from
  5 expected events and McNemar's from 20 discordant pairs are on target (0.0245–0.025;
  0.0506). The maxima are held to the values of §4 (score 0.037/0.043, 0.030/0.032,
  0.028/0.028; McNemar 0.053) within the gate's band for exactly computed rates; McNemar's
  measured maximum is 0.0536. The exact tests stay at most nominal
  everywhere (0.025 a tail; paired 0.044). Tango's interval misses each side at a mean of
  0.023–0.025 from 5 discordant pairs.
- **Monte Carlo cells.** The t-test has 10,000 data sets a cell, the route 2,000. The lognormal
  route holds 0.025–0.032 a tail on log sd 1 from 10 to 1,000 values, and per visitor 0.027 and
  0.032 at 10,000. The skewed cells of §5 are strict expected failures:
    - Gamma 0.5 at 30 values, 0.109 and 0.046;
    - Lomax 3 at 100, lower 0.083;
    - skewed paired differences at 100, lower 0.118.
  One cell is a non-strict expected failure: lognormal sd 1.5 at 100 values, lower 0.041. The
  check rejects 5.6% of those samples, and the t-test then rejects low in about a fifth of them.
  The lognormal test alone gives 0.026 and 0.029. §4.3's 1,500-set prototype did not run this
  cell through the route, and `docs/sample-tests.md` states it.
- **Validation.** R notebook 21 has 4,738 checks in about 5 s, against base R only. The lognormal
  test is compared with R's own 400,000 draws of eq. (2.5), within Monte Carlo error. The public
  functions carry `__test__ = False` because their names start with `test_`; without it pytest
  would collect them when a test module imports them.

FOE's tests compare arms of an experiment. This item adds hypothesis tests on samples outside an
experiment: whether a rate or a mean in existing data differs from a stated value, and whether two
measurements on the same units differ. The only one-sample tests today are the sequential and
group-sequential engines' tests of a rate against `baseline_cr`.

## 1. Estimands and inputs

| Test | Estimand | Null | Input |
|---|---|---|---|
| One rate | p, the share of units with the event | p = p₀, 0 < p₀ < 1 | events x of n units |
| One mean | μ = E(Y) | μ = μ₀ | values, or n, mean and sd for the t-test |
| Paired rates | λ = p₁₊ − p₊₁, the difference between the two measurements' rates | λ = λ₀ (default 0), −1 < λ₀ < 1 | n pairs and the discordant counts b (yes, no) and c (no, yes), or the 2 × 2 table |
| Paired means | δ = E(Y₁ − Y₂) | δ = δ₀ (default 0) | the two measurements per unit, or their differences |

Each test is two-sided or one-sided (`greater`, `less`) at level α, and reports the estimate, a
1 − α interval (two-sided; one-sided tests report the matching one-sided bound), the p-value and
the statistic. p₀, μ₀, λ₀ and δ₀ are stated by the caller: a value estimated from other data
carries uncertainty the test does not see (§9).

## 2. Methods

### 2.1 One rate

- **Corrected score test** (Laud 2017, Appendix A.4; FOE's `one_sample_score_z`, C1.9):
  S = x/n − p₀, V = p₀(1 − p₀)/n, μ₃ = p₀(1 − p₀)(1 − 2p₀)/n², and Z solves eq. (3),
  Z = S/√V − (Z² − 1)μ₃/(6V^1.5). Upper tail: Z > z₁₋α/₂; lower tail: Z < −z₁₋α/₂.
- **Its interval**: the values p₀ in (0, 1) the test does not reject, Z(p₀) = ±z₁₋α/₂ solved for
  p₀ numerically in (0, 1), searched outward from x/n as the C1.10 intervals are (whether Z is
  monotone in p₀ for every x and n is checked in the implementation); at x = 0 the lower limit
  is 0, at x = n the upper limit 1.
  A test and its interval then always agree.
- **Exact (Clopper–Pearson)**: one-sided p-values P(X ≥ x) and P(X ≤ x) under Bin(n, p₀); the
  interval solves P(X ≥ x | p_L) = α/2 and P(X ≤ x | p_U) = α/2 (NIST e-Handbook §7.2.4.1, which
  gives the interval as Beta quantiles). Two-sided p-value: twice the smaller tail, at most 1 (the
  convention of Fagerland et al. 2013, eq. 4).
- **Mid-p**: each one-sided p-value less half the probability of the observed count (Fagerland
  et al. 2013, eq. 5, define it for the paired case, a binomial at ½; here the same construction
  at p₀); the interval inverts it.

### 2.2 One mean

- **t-test** (NIST e-Handbook §1.3.5.2, §7.2.2): T = (Ȳ − μ₀)/(s/√n) against t with n − 1
  degrees of freedom; interval Ȳ ± t₁₋α/₂,ₙ₋₁ s/√n.
- **Lognormal test** (Krishnamoorthy & Mathew 2003, eq. (2.5), the one-sample case; FOE's
  `foe/continuous/lognormal.py`, C1.11): for positive values with log mean ȳ and log sd s over k
  values, the generalized variable for η = log μ is
  T = ȳ − (Z/(U/√(k − 1))) s/√k + s²/(2U²/(k − 1)), Z ~ N(0, 1), U² ~ χ²(k − 1). The interval for
  μ is exp of the α/2 and 1 − α/2 quantiles of the draws; the generalized p-value is the share of
  draws on the other side of log μ₀ (one-sided), doubled for two-sided. 100,000 draws from a
  stream keyed to the data, as in C1.11.
- **Per visitor** (values with zeros): μ = p E(Y | Y > 0); log μ adds a normal draw for log p,
  log p̂ − Z′√((1 − p̂)/(n p̂)) (delta method; C1.11's construction, not the paper's). Tian
  (2005) gives a generalized-variable method for zero-inflated lognormal data; no free copy was
  found, so it is not used.
- **Route** (as C1.11): D'Agostino's K² on the log values of the positive values at 5% (from 8
  values); passing data take the lognormal test, other data the t-test. Data with a value ≤ 0
  other than the per-visitor zeros take the t-test.

### 2.3 Paired rates

Of n pairs, b have the event on the first measurement only and c on the second only;
λ̂ = (b − c)/n.

- **Tango's score test and interval** (Tango 1998; formula as stated by Romano et al. 2013, §1,
  and in a trial's statistical analysis plan, §11.6, NCT05875701): for H₀: λ = λ₀,

  Z = (b − c − nλ₀)/√(n(2p̂₂₁ + λ₀(1 − λ₀))),

  with p̂₂₁ the restricted maximum-likelihood estimate of the (no, yes) cell probability,
  p̂₂₁ = (√(B² − 4AC) − B)/(2A), A = 2n, B = −b − c + (2n − b + c)λ₀, C = −cλ₀(1 − λ₀). The
  interval is the set of λ₀ with |Z| ≤ z₁₋α/₂. At λ₀ = 0, p̂₂₁ = (b + c)/(2n) and Z is
  McNemar's z = (b − c)/√(b + c) (Fagerland et al. 2013, eq. 1), so the test of no difference
  and the interval agree.
- **Exact conditional** (Fagerland et al. 2013, eq. 3–4): b given b + c is Bin(b + c, ½) under
  λ = 0. **Mid-p** (eq. 5): the exact p-value less the probability of the observed b. Both test
  λ = 0 only.
- **Adjusted Wald** (Bonett & Price, as stated by Romano et al. 2013): add 1 to b and c and 2 to
  n in the Wald interval. Measured, not proposed: it does not invert the test.
- The concordant cells enter only through n.

### 2.4 Paired means

t-test on the differences dᵢ = Y₁ᵢ − Y₂ᵢ (NIST e-Handbook §7.3.1.1): T = (d̄ − δ₀)/(s_d/√n),
n − 1 degrees of freedom. The lognormal route does not apply: differences take both signs.

## 3. Edge cases

- One rate: n = 0 or x outside [0, n] is refused; p₀ must be in (0, 1). x = 0 or x = n give a
  one-sided interval end at 0 or 1.
- t-tests: n < 2 is refused; s = 0 gives no test (`insufficient_variance`, p-value None).
- Lognormal route: fewer than 8 positive values takes the t-test; per visitor, fewer than 3
  values above zero takes the t-test.
- Paired rates: b + c = 0 gives Z = 0 at λ₀ = 0 (p-value 1) and an interval from Tango's
  statistic, which stays defined through the concordant pairs (λ₀(1 − λ₀) > 0).
- Missing values are refused, not dropped; for paired data a pair with a missing value is refused.

## 4. Evidence

### 4.1 One rate (exact, by enumeration)

Seven n from 10 to 10,000 and 160 values of p from 0.0005 to 0.5; per cell the probability of
rejecting in each tail when p₀ is the true rate (nominal 0.025 a tail). An interval that inverts
the test misses p on each side with the same probabilities. Mean and maximum over the cells in
each band of expected events np:

| np | Corrected score | Exact | Mid-p | Score (uncorrected) | Wald |
|---|---|---|---|---|---|
| < 5 (563 cells) | upper 0.021 / 0.056, lower 0.004 / 0.058 | 0.011 / 0.025, 0.001 / 0.025 | 0.019 / 0.049, 0.003 / 0.049 | 0.048 / 0.163, 0.001 / 0.035 | 0.002 / 0.057, 0.54 / 0.995 |
| 5–20 (185) | 0.025 / 0.037, 0.025 / 0.043 | 0.018 / 0.025, 0.015 / 0.025 | 0.024 / 0.035, 0.024 / 0.040 | 0.032 / 0.048, 0.016 / 0.033 | 0.011 / 0.055, 0.063 / 0.125 |
| 20–100 (170) | 0.025 / 0.030, 0.025 / 0.032 | 0.021 / 0.025, 0.021 / 0.025 | 0.025 / 0.030, 0.025 / 0.032 | 0.028 / 0.037, 0.021 / 0.030 | 0.016 / 0.028, 0.040 / 0.064 |
| ≥ 100 (202) | 0.025 / 0.028, 0.025 / 0.028 | 0.024 / 0.025, 0.023 / 0.025 | 0.025 / 0.028, 0.025 / 0.028 | 0.026 / 0.030, 0.024 / 0.028 | 0.022 / 0.028, 0.029 / 0.037 |

- From 5 expected events the corrected score is on target in each tail (means 0.025, maxima
  from discreteness), and it is mid-p to the third decimal from 20 events.
- Below 5 expected events no asymptotic test holds a tail: the corrected score's worst tail is
  0.058; only the exact test stays at or below 0.025, at a mean of 0.011.
- The uncorrected score's upper tail reaches 0.163; Wald's lower tail 0.995 (x = 0 rejects
  every p₀).

### 4.2 Paired rates (exact, by enumeration over b and c)

n from 10 to 500 pairs; discordant probability q from 0.02 to 0.7; λ from 0 to 0.2 (λ < q; by
symmetry negative λ swaps the tails). Tests at λ = 0, two-sided at 5%, by expected discordant
pairs nq:

| nq | McNemar (= Tango at 0) | Exact conditional | Mid-p |
|---|---|---|---|
| < 5 (13 cells) | mean 0.016, max 0.049 | 0.001, 0.005 | 0.005, 0.018 |
| 5–20 (9) | 0.044, 0.047 | 0.019, 0.026 | 0.038, 0.046 |
| ≥ 20 (14) | 0.051, 0.053 | 0.036, 0.044 | 0.048, 0.050 |

Fagerland et al. (2013, Table 4), over 9,595 scenarios with 10–100 pairs: maximum 5.37% for
McNemar's test, 4.95% for mid-p, 3.67% for the exact conditional test. Their Table 6 examples
(b = 1, c = 7: 0.0339, 0.0703, 0.0391) are reproduced.

Intervals, all λ, non-coverage per side (nominal 0.025), mean / maximum:

| nq | Tango | Adjusted Wald | Wald |
|---|---|---|---|
| < 5 (35 cells) | upper 0.007 / 0.032, lower 0.008 / 0.024 | 0.003 / 0.016, 0.004 / 0.026 | 0.015 / 0.059, 0.153 / 0.817 |
| 5–20 (31) | 0.024 / 0.031, 0.023 / 0.031 | 0.016 / 0.030, 0.020 / 0.030 | 0.031 / 0.055, 0.036 / 0.057 |
| ≥ 20 (60) | 0.025 / 0.027, 0.025 / 0.027 | 0.023 / 0.026, 0.025 / 0.029 | 0.027 / 0.036, 0.027 / 0.034 |

Romano et al. (2013) report Tango's mean coverage 0.95–0.96 by n and over-coverage (0.97–0.98)
for |λ| of 0.25–0.30; their grid starts at 10 pairs.

### 4.3 One mean (Monte Carlo)

Per tail at 0.025; t-test 40,000 data sets (10,000 at n = 10,000; Monte Carlo error about
0.0008), lognormal test 1,500 data sets of 10,000 draws (about 0.004):

| Data | n | t: upper, lower | Lognormal test: upper, lower |
|---|---|---|---|
| normal | 10–10,000 | 0.023–0.025, 0.025–0.027 | — |
| lognormal sd 0.5 | 10 / 100 / 1,000 | 0.006 / 0.015 / 0.021, 0.074 / 0.042 / 0.031 | 0.031 / 0.031 / 0.031, 0.028 / 0.032 / 0.030 |
| lognormal sd 1 | 10 / 100 / 1,000 / 10,000 | 0.001 / 0.005 / 0.014 / 0.021, 0.164 / 0.077 / 0.042 / 0.033 | 0.042 / 0.024 / 0.024, 0.022 / 0.022 / 0.021 |
| lognormal sd 1.5 | 10 / 100 / 1,000 / 10,000 | 0.000 / 0.001 / 0.005 / 0.013, 0.281 / 0.151 / 0.077 / 0.048 | 0.026 / 0.030 / 0.028, 0.022 / 0.023 / 0.023 |
| gamma shape 0.5 | 10 / 100 / 1,000 / 10,000 | 0.002 / 0.009 / 0.018 / 0.024, 0.138 / 0.056 / 0.034 / 0.027 | — |
| per visitor, 5% buy, lognormal sd 1 | 1,000 / 10,000 / 100,000 visitors | 0.003 / 0.015 / 0.016, 0.083 / 0.039 / 0.024 | 0.025 / 0.025 / 0.019, 0.021 / 0.024 / 0.019 |

- On right-skewed data the t-test claims "below μ₀" too often and "above μ₀" too rarely; the
  error shrinks with n but is 0.048 at 10,000 values for lognormal sd 1.5.
- The lognormal test holds both tails on lognormal data at every n (0.019–0.042; the 0.042 cell
  at n = 10 is 4 Monte Carlo errors above 0.025).

The route of §2.2 (1,500 data sets, 5,000 draws):

| Data | n | Check passes | Routed: upper, lower |
|---|---|---|---|
| lognormal sd 1 | 10 / 30 / 100 / 1,000 | 0.94–0.96 | 0.027 / 0.036 / 0.031 / 0.027, 0.028 / 0.032 / 0.032 / 0.021 |
| gamma 0.5 | 10 / 30 / 100 / 1,000 | 0.78 / 0.39 / 0.02 / 0.00 | 0.072 / 0.097 / 0.019 / 0.022, 0.033 / 0.055 / 0.063 / 0.035 |
| gamma 2 | 10 / 30 / 100 / 1,000 | 0.89 / 0.74 / 0.34 / 0.00 | 0.030 / 0.023 / 0.021 / 0.028, 0.021 / 0.021 / 0.027 / 0.032 |
| Lomax shape 3 | 10 / 30 / 100 / 1,000 | 0.89 / 0.73 / 0.36 / 0.00 | 0.040 / 0.034 / 0.044 / 0.007, 0.037 / 0.057 / 0.077 / 0.051 |

On skewed data that is not lognormal, small samples pass the check and the lognormal test then
errs upward (gamma 0.5: up to 0.097 at n = 30), larger samples fail it and the t-test errs
downward (Lomax: 0.077 at n = 100). No route holds: §5.

### 4.4 Paired means (Monte Carlo, t on the differences)

| Pairs | n | upper, lower |
|---|---|---|
| both lognormal sd 1 (differences symmetric) | 10 / 100 / 10,000 | 0.017 / 0.024 / 0.024, 0.016 / 0.023 / 0.025 |
| lognormal sd 1.5 against gamma shape 2, equal means (differences skewed) | 10 / 100 / 1,000 / 10,000 | 0.000 / 0.002 / 0.006 / 0.014, 0.166 / 0.125 / 0.069 / 0.041 |

When the two measurements have the same distribution the differences are symmetric and the
t-test holds; when their shapes differ the differences are skewed and it errs as in §4.3.

Prototype runtime: the binary enumerations 2 s, the Monte Carlo 50 s.

## 5. What no method fixes

A test of a mean cannot hold its level over all skewed distributions (Bahadur & Savage 1956; the
C1.11 note, §3.3, and `docs/risk-flags.md`): the sample cannot show a tail it has not drawn. The
lognormal route covers lognormal data; on other skewed data and on skewed differences the error
is that of §4.3–§4.4, and the docs state it as C1.11's do. No flag is raised for it, because the
data cannot show it.

## 6. Output

- A module `foe.hypothesis` (decision 5) with `test_rate`, `test_mean`, `test_paired_rates` and
  `test_paired_means`, each returning a `SampleTestResult`: `estimand`, `estimate`, `ci`,
  `p_value`, `statistic`, `method`, `alternative`, `alpha`, `null_value`, `n`, `risk_flags`,
  `diagnostics` (the route's check, draws and seed), `analysis_settings` with the input hash, and
  `conclusion`. JSON and NumPy forms as every result (ground rule 9).
- Flags: `sparse_conversions` (fewer than 5 events or 5 non-events; paired: fewer than 5
  discordant pairs), `insufficient_variance`. No new flag codes.
- No `recommend()` and no analysis plan: the result is a test, not an action.
- `docs/sample-tests.md`: the methods, the measured errors of §4 and the limits of §5.
- Fragment `sample-tests.added.md`; a minor release.

## 7. Validation

- **R notebook 21**: the exact and mid-p tests and intervals, the t-tests (one-sample and
  paired), McNemar's test and the exact conditional test against base R; the corrected score and
  Tango's statistic and interval from their definitions in base R; the lognormal test's draws
  against an independent R implementation of eq. (2.5).
- **Worked cases** (C1.6): NIST §7.2.2 (ten wafer counts, μ₀ = 50: t = 1.782, not rejected),
  §1.3.5.2 (ZARR13: 95% limits 9.258242 and 9.264679), §7.2.4.1 (4 of 20: exact 90% interval
  about 0.071 to 0.400); Fagerland et al. (2013), Table 6 (both examples, all four p-values).
- **Calibration slice** `tests/calibration/test_sample_tests.py`: the enumerations of §4.1–§4.2
  as exact checks (each tail within the bands of §4 from 5 expected events; the exact test at
  most α/2 everywhere), and §4.3–§4.4's lognormal and normal cells by Monte Carlo; the skewed
  cells as strict expected failures, as `HEAVY_TAILS`. Target under 2 minutes.

## 8. Sources

- **Laud (2017)**, *Equal-tailed confidence intervals for comparison of rates*, Pharm. Stat.
  16(5). Tier 1 (accepted manuscript, White Rose eprints 116496), read for C1.9: Appendix A.4
  (single rate), eq. (3).
- **Krishnamoorthy & Mathew (2003)**, JSPI 115. Tier 1 (first author's university page), read for
  C1.11: eq. (2.5).
- **Fagerland, Lydersen & Laake (2013)**, *The McNemar test for binary matched-pairs data: mid-p
  and asymptotic are better than exact conditional*, BMC Med. Res. Methodol. 13:91. Tier 1 (open
  access, PubMed Central PMC3716987): eq. (1)–(6), Table 4 (error rates by enumeration), Table 6
  (examples).
- **Tango (1998)**, *Equivalence test and confidence interval for the difference in proportions
  for the paired-sample design*, Stat. Med. 17(8). Paywalled. Tier 2, checked via open sources;
  equation numbers not verified: Romano, Kim, Rodriguez de Gil, Pham, Wu, Nguyen & Kromrey (2013),
  *Interval estimation for the difference between correlated proportions*, JSM Proceedings,
  Social Statistics Section, pp. 2709–2718 (open on the ASA's proceedings site), state the
  statistic and the restricted estimate in full; the statistical analysis plan of trial
  NCT05875701 (§11.6, open on the trial registry) states the same restricted estimate. Both cite
  Tango (1998).
- **Bonett & Price (2011)**, adjusted Wald for paired proportions: as stated by Romano et al.
  (2013); measured, not adopted.
- **NIST/SEMATECH e-Handbook of Statistical Methods** (public domain): §1.3.5.2 and §7.2.2
  (one-sample t), §7.3.1.1 (paired t), §7.2.4.1 (score and exact intervals for a proportion).
- **Bahadur & Savage (1956)**: as in C1.11 (tier 2).
- Not used: Brown, Cai & DasGupta (2001, Stat. Sci.) and Agresti & Coull's comment: the open
  copies could not be retrieved (HTTP 403, redirect); Newcombe (1998), Agresti & Min (2005),
  Fagerland, Lydersen & Laake (2014) and Tian (2005): no free copy found.

## 9. What this does not do

- Two independent samples: the A/B engines do that.
- Medians, quantiles, variances and goodness of fit.
- Equivalence and non-inferiority margins (they follow from the intervals; a later item).
- Corrections for many tests on the same data: B3's corrections apply when they land (decision
  6).
- A null value estimated from other data: the test treats it as known; the docs say so.

## 10. Decisions

Each decision states what was chosen and why; the alternative follows.

1. **One rate: the corrected score test and its interval by default; `method="exact"` and
   `"mid-p"` on request; `sparse_conversions` below 5 events or non-events.** It is on target from
   5 expected events, and it is FOE's statistic elsewhere. Alternatives:
   - exact by default: never above α/2 a tail, but conservative (0.011 a tail below 5 events,
     0.021 at 20–100);
   - switch to exact automatically below 5 observed events: a method chosen by the data, which
     the result would have to report.
2. **One mean: C1.11's route** (lognormal test when the log values pass the check, the t-test
   otherwise; per visitor with C1.11's construction). Alternatives:
   - the t-test only, with the docs' error table: 0.16 a tail at 10 lognormal values;
   - the lognormal test only on request.
3. **Paired rates: Tango's score test and interval by default** (McNemar's test at λ₀ = 0, so the
   test and interval agree); `method="mid-p"` and `"exact"` for λ₀ = 0. Alternatives:
   - mid-p by default (never above 5% in Fagerland et al.'s scenarios), with Tango's interval,
     which can then disagree with the test;
   - the adjusted Wald interval: simpler, conservative at small counts, does not invert the test.
4. **Paired means: the t-test on the differences**, with the error on skewed differences stated in
   the docs. Alternative: refuse or flag skewed differences: the data cannot show whether the
   skew is in the tail (§5).
5. **A module `foe.hypothesis`, four functions, one result model**, outside `analyze()`.
   Alternatives: one function with a `kind` argument; or in `foe.stats`.
6. **No multiple-testing correction in this item.** Alternative: an `adjust=` option across a
   batch of tests, before B3.
7. **Summaries accepted where the method allows** (a rate's x and n; the t-tests' n, mean and sd;
   paired rates' b, c and n); raw values otherwise. Alternative: raw values only.
8. **Released as an addition** (`added` fragment, minor release).
