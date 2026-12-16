# Lin's adjustment keeps its error rate with arms of unequal size and covers the population effect

`run_lin_adjustment` tested every outcome with an HC3 standard error and a normal reference. With
arms of unequal size that statistic is skewed on conversions: it rejected too often in the
direction "the smaller arm is lower", up to 19.6% at a nominal 5% with 0.5 expected conversions in
the smaller arm and 7.6% with 12.5, and its intervals missed on the same side. And when a variant
changed how the outcome depends on the covariate, `ci` missed the effect in the population in
3.2–4.1% of experiments per tail at a nominal 2.5%, however large the sample.

What changes for callers:

- **Binary outcomes** (every value 0 or 1) are now tested with a skewness-corrected score built
  from the regression: the binomial variance and skewness at the regression fitted under the
  null. `ci` and `ci_relative` are the values that test does not reject, and
  `ci_relative_method` is now `"scas"`. On the calibration grid the false-positive rate is at most
  5.3% at a nominal 5%, and each interval tail misses at most 3.1% at a nominal 2.5% (with about
  3 expected conversions in the smaller arm).
- **Every outcome**: `std_err`, the test and the intervals include the variance of the covariate
  mean, (b_challenger − b_control)² Σ(x − x̄)² / N². `ci` now covers the effect in the population
  when the slopes differ (2.3–2.7% per tail). When a variant scales the outcome without changing
  its dependence on the covariate, the term is small: on lognormal data with a 30% lift
  `std_err` grows by about 0.4% in the median data set, and by 2–5% in one data set in twenty.
- **`ci_relative` on binary outcomes** is now defined when the challenger has no conversions (its
  lower limit is −100%). Its lower limit is never below −100%; its upper limit is +∞ when the
  control mean is too imprecise to bound the ratio.
- **Slower on binary outcomes**: with 1,000,000 rows and three challengers, about 1.6 s instead of
  1.0 s with a whole-number covariate (such as pre-period sessions) and about 4.3 s instead of
  1.1 s with a continuous one.

Heavy-tailed continuous outcomes are unchanged: with unequal arms the test of means still exceeds
its level (up to 7.7% at a nominal 5% on lognormal data with shape 1.5). Re-run covariate-adjusted
analyses of conversions with arms of unequal size.
