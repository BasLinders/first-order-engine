# Tests on one sample and on paired samples

`foe.hypothesis` tests hypotheses about existing data, outside an experiment. It can test whether
a rate or a mean differs from a value you state in advance, and whether two measurements on the
same units differ. Comparing the arms of an experiment is the job of the A/B engines and
`analyze()`.

| Function | Tests | Default method | On request |
|---|---|---|---|
| `test_rate` | one rate p against p₀ | corrected score test and its interval | `method="exact"` (Clopper–Pearson), `"mid-p"` |
| `test_mean` | one mean μ against μ₀ | the lognormal test when the data look lognormal, the t-test otherwise | `method="t"` |
| `test_paired_rates` | λ = p(first) − p(second) against λ₀ (default 0) | Tango's score test and interval | `method="exact"`, `"mid-p"` (λ₀ = 0 only) |
| `test_paired_means` | δ = E(first − second) against δ₀ (default 0) | t-test on the differences | — |

```python
from foe.hypothesis import test_mean, test_paired_rates, test_rate

r = test_rate(4, 20, null_value=0.1)
r.p_value, r.ci          # 0.1626, (0.0687, 0.4115)
r.risk_flags             # [sparse_conversions]: fewer than 5 events
print(r.conclusion)
# The rate is 0.2 (4 of 20), against 0.1 under the null. By the corrected score test,
# p = 0.1626; 95% interval 0.06871 to 0.4115. Not significant at alpha = 0.05: the data
# do not show that it differs from 0.1.

# 2 x 2 table of pairs: [[both, first only], [second only, neither]]
test_paired_rates(table=[[1, 1], [7, 12]]).p_value                  # 0.0339
test_paired_rates(table=[[1, 1], [7, 12]], method="mid-p").p_value  # 0.0391
```

## Inputs

- **Values or summaries.** `test_rate` takes `events` and `n`, or `values=` (0 or 1 per unit).
  `test_mean` takes the values, or `n`, `mean` and `sd` (the sample standard deviation); summaries
  always go to the t-test. `test_paired_rates` takes `b` (event on the first measurement only),
  `c` (on the second only) and `n` pairs, or `table=`, or `first=` and `second=` (0 or 1 per unit).
  `test_paired_means` takes `first` and `second`, or `differences=`, or `n`, `mean` and `sd` of the
  differences.
- **Alternatives.** `alternative` is `"two-sided"` (default), `"greater"` or `"less"`. A
  one-sided test reports the matching one-sided bound at level α. The other end of the interval
  is the end of the range: 0 or 1 for a rate, 0 or ∞ for the lognormal test's mean, −1 or 1 for a
  paired difference, ±∞ for a t-test.
- **Missing values** are refused, not dropped. For paired data that includes a pair with one
  missing value.
- **The null value is a number you state in advance.** If you estimated it from other data, that
  estimate has its own uncertainty, and the test does not account for it.

## Methods

### One rate

- **Corrected score test** (Laud 2017, Appendix A.4): the score statistic with a skewness
  correction. The interval is every p₀ the test does not reject, so the test and the interval
  always agree. At 0 events the lower limit is 0; at n events the upper limit is 1.
- **Exact**: the binomial tails P(X ≥ x) and P(X ≤ x) under p₀, with the two-sided p-value twice
  the smaller tail (at most 1). The interval is Clopper–Pearson.
- **Mid-p**: each tail less half the probability of the observed count; the interval inverts it.

### One mean

`method="auto"` (the default) uses the **lognormal test** when all four of these hold:

- no value is negative;
- at least 8 values are above zero;
- μ₀ > 0;
- D'Agostino's normality test on the log of the positive values does not reject at 5%.

Otherwise it uses the **t-test**. `diagnostics["route"]` and `diagnostics["reason"]` say which
test was used and why:

| `reason` | Meaning |
|---|---|
| `check` | the normality check on the log values decided |
| `caller` | `method="t"` |
| `negative values` | a value is below zero |
| `null value not positive` | μ₀ ≤ 0 |
| `summaries` | `n`, `mean` and `sd` were passed |

- **Lognormal test** (Krishnamoorthy & Mathew 2003, eq. (2.5)): a generalized test of log μ from
  100,000 draws. The interval runs from exp of the α/2 quantile of the draws to exp of the
  1 − α/2 quantile. The p-value is the share of draws on the other side of log μ₀, doubled for a
  two-sided test. The draws come from a fixed seed and a stream keyed to the data, so the same
  data always give the same result.
- **Zeros (per visitor):** when some values are 0, they are units without a value. The mean is
  then the share of units above zero times their mean, and its uncertainty adds to that of the
  log mean. `diagnostics["unit"]` is `per_visitor`. Without zeros it is `per_transaction`.
- **t-test**: T = (ȳ − μ₀)/(s/√n) with n − 1 degrees of freedom.

On positive data that look lognormal, such as counts far from zero, the default is the lognormal
test. Pass `method="t"` for the textbook t-test.

### Paired rates

- **Tango's score test** (Tango 1998): the statistic uses the restricted maximum-likelihood
  estimate under λ = λ₀. At λ₀ = 0 it is McNemar's test. The interval is every λ₀ the test does
  not reject.
- **Exact conditional**: b given b + c is binomial with probability ½. **Mid-p** subtracts half
  the probability of the observed b. Both test λ₀ = 0 only. With either one, the interval is
  still Tango's interval (`diagnostics["interval_method"]`), so near the boundary of significance
  the interval can disagree with the p-value.
- With no discordant pairs (b = c = 0) the p-value is 1, and Tango's interval stays defined.

### Paired means

The t-test on the differences. The lognormal test does not apply, because differences take
both signs.

## Output

Each function returns a `SampleTestResult` with these fields:

- `estimand`, `estimate`;
- `ci`, `p_value`, `statistic` and `is_significant`;
- `method`, `alternative`, `alpha`, `null_value` and `n`;
- `risk_flags`, `diagnostics` and `conclusion`;
- `analysis_settings`, with the input hash, and for the lognormal test also the draws, the seed
  and the unit.

`to_arrays()` gives the numbers as NumPy arrays. `foe.schemas` reads and writes the result as
JSON.

`statistic` depends on the method:

| Method | `statistic` |
|---|---|
| score | Z |
| Tango | Z |
| t | T |
| lognormal | log of the estimate minus log μ₀ |
| exact, mid-p | `None` |

Flags (see [risk flags](risk-flags.md)):

- `sparse_conversions`: fewer than 5 events or 5 non-events (one rate), or fewer than 5
  discordant pairs (paired rates).
- `insufficient_variance`: all values (or differences) are equal, so a t-test has no standard
  error. `p_value`, `ci` and `statistic` are then `None`.

The result is a test, not an action: there is no recommendation and no analysis plan. When you run
many tests on the same data, no correction for multiple testing is applied.

## How often each test is wrong

The calibration gate (`tests/calibration/test_sample_tests.py`) measures, for each tail, how
often a test rejects when the null is true (nominal α/2 = 0.025 a tail at α = 0.05). The binary
cells are computed exactly, by enumerating every count; the cells for means use 10,000 simulated
data sets (2,000 for the lognormal route).

### One rate

These rates come from exact enumeration over n from 10 to 10,000 and 160 values of p, grouped by
the expected number of events np. Each cell shows the mean and the maximum over the cells in that
band:

| np | Corrected score, upper / lower tail | Exact | Mid-p |
|---|---|---|---|
| < 5 | 0.021 / 0.056, 0.004 / 0.058 | at most 0.025 | at most 0.049 |
| 5–20 | 0.025 / 0.037, 0.025 / 0.043 | at most 0.025 | 0.024 / 0.035, 0.024 / 0.040 |
| 20–100 | 0.025 / 0.030, 0.025 / 0.032 | at most 0.025 | 0.025 / 0.030, 0.025 / 0.032 |
| ≥ 100 | 0.025 / 0.028, 0.025 / 0.028 | at most 0.025 | 0.025 / 0.028, 0.025 / 0.028 |

- From 5 expected events the corrected score test is on target on average in each tail. The
  maximum is above 0.025 because the counts are discrete.
- Below 5 events no asymptotic test holds a tail. This is when `sparse_conversions` is raised.
- Only the exact test stays at or below 0.025 everywhere. The price is that it rejects too
  rarely: a mean of 0.011 a tail below 5 events, and 0.021 at 20–100.

### Paired rates

These come from exact enumeration over n from 10 to 500 pairs and discordant probability q from
0.02 to 0.7, at λ = 0 and two-sided α = 0.05. The bands are by the expected number of discordant
pairs nq:

| nq | McNemar (Tango at λ₀ = 0) | Exact conditional | Mid-p |
|---|---|---|---|
| < 5 | mean 0.016, max 0.049 | 0.001, 0.005 | 0.005, 0.018 |
| 5–20 | 0.044, 0.047 | 0.019, 0.026 | 0.038, 0.046 |
| ≥ 20 | 0.051, 0.054 | 0.036, 0.044 | 0.048, 0.050 |

Tango's interval at λ from 0 to 0.2 misses on each side at a mean of 0.023 to 0.025 from 5
expected discordant pairs, with a maximum of 0.031.

### One mean

These come from Monte Carlo, with each tail nominal 0.025. The t-test column is from the
derivation note's runs (40,000 data sets); the default-route column is from the calibration gate
(10,000 data sets for normal data, 2,000 otherwise, so a Monte Carlo error of about 0.0035):

| Data | n | t-test: upper, lower | Default route: upper, lower |
|---|---|---|---|
| normal | 10 / 100 / 1,000 | — | 0.026 / 0.026 / 0.024, 0.025 / 0.025 / 0.027 (t-test) |
| lognormal, log sd 1 | 10 / 100 / 1,000 | 0.001 / 0.005 / 0.014, 0.164 / 0.077 / 0.042 | 0.027 / 0.025 / 0.029, 0.032 / 0.027 / 0.028 |
| lognormal, log sd 1.5 | 100 | 0.001, 0.151 | 0.025, 0.041 |
| per visitor, 5% above zero, log sd 1 | 10,000 | 0.015, 0.039 | 0.027, 0.032 |
| gamma, shape 0.5 | 30 | — | 0.109, 0.046 |
| Lomax, shape 3 | 100 | — | 0.038, 0.083 |

- On right-skewed data the t-test says "below μ₀" too often and "above μ₀" too rarely. The error
  shrinks as n grows, but slowly.
- On lognormal data the default route holds both tails within Monte Carlo error, except at log
  sd 1.5 and 100 values, where the lower tail is 0.041. The check rejects about 6% of those
  samples, and those go to the t-test, which errs low. The lognormal test alone stays at
  0.026–0.029.

### Paired means

| Differences | n | t-test: upper, lower |
|---|---|---|
| symmetric (both measurements lognormal, log sd 1) | 10 / 100 | 0.017 / 0.024, 0.018 / 0.021 |
| skewed (lognormal log sd 1.5 against gamma shape 2, equal means) | 100 | 0.002, 0.118 |

When both measurements have the same distribution, the differences are symmetric and the t-test
holds. When their shapes differ, the differences are skewed and the t-test errs as it does for one
skewed sample.

## What no method fixes

No test of a mean holds its level over every skewed distribution. The sample cannot show a tail it
has not drawn (Bahadur & Savage 1956; see also [risk flags](risk-flags.md)).

- On lognormal data the default route handles the skew.
- On other skewed data the error is as in the tables above. For example:
    - a small Gamma sample passes the check, and the lognormal test then errs upward (0.11 in
      the upper tail at 30 values);
    - a larger Lomax sample fails the check, and the t-test then errs downward (0.083 in the lower
      tail at 100 values).
- Skewed paired differences make the t-test err in the same way.

No flag is raised for these cases, because the data cannot show them.

Not covered:

- two independent samples (use the A/B engines);
- medians, quantiles, variances and goodness of fit;
- equivalence and non-inferiority margins;
- corrections for many tests.

## Sources and checks

The derivation, the evidence and the decisions are in the
[derivation note](dev/derivations/sample-tests.md). R notebook 21 checks every method against
base R. The worked cases reproduce these published results:

- NIST e-Handbook §7.2.2: the one-sample t-test on wafer counts;
- NIST §1.3.5.2: the ZARR13 confidence limits;
- NIST §7.2.4.1: the exact interval for 4 of 20;
- Fagerland et al. (2013), Table 6: the paired tests.
