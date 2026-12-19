# hypothesis tests on one sample and on paired samples

A new package, `foe.hypothesis`, tests hypotheses about existing data, outside an experiment. Each
function returns a `SampleTestResult` with the estimate, the interval, the p-value, the statistic,
flags, diagnostics and a one-paragraph conclusion, in JSON and NumPy forms.

- **`test_rate`**: one rate against a stated p₀. By default it uses Laud's corrected score test and
  the interval that inverts it. From 5 expected events each tail is at 0.025 on average (nominal
  0.025). `method="exact"` (Clopper–Pearson) never rejects more than nominal; `method="mid-p"`
  is also available. Fewer than 5 events or non-events raises `sparse_conversions`.
- **`test_mean`**: one mean against a stated μ₀. It uses the generalized lognormal test when the
  log values pass a normality check; zeros count as units without a value (per visitor). Other
  data get the t-test, and `method="t"` asks for it. On lognormal data the t-test rejects "below
  μ₀" in 16% of samples of 10 values (nominal 2.5%). The lognormal route rejects in 2.5–4.1%.
- **`test_paired_rates`**: the difference between two measurements' rates on the same units, by
  Tango's score test and interval (McNemar's test at a difference of 0). The exact conditional
  and mid-p tests of no difference are available with `method=`. It takes the discordant counts,
  the 2 × 2 table or the two 0/1 columns.
- **`test_paired_means`**: the t-test on the differences of two measurements.
- Summaries are accepted where the method allows: events and n, or n, mean and sd.
- On right-skewed data that is not lognormal, no test of a mean holds its level. The new guide,
  `docs/sample-tests.md`, gives the measured error rates.
- New result model `SampleTestResult` with enums `SampleEstimand` and `SampleTestMethod`; new
  schema `SampleTestResult.json`. No new flag codes.
