# more power from covariate adjustment of conversion rates

`run_lin_adjustment` overstated the variance of a binary outcome when the covariates are skewed or
strongly predictive and the conversion rate is low. The test then found fewer real effects than a
test without covariates. This is repaired.

- **What changes:** for binary outcomes `p_value`, `ci`, `ci_relative` and `variance_ratio`, and so
  sometimes `is_significant`. Intervals are usually narrower. In simulations with a 1% conversion
  rate, 20,000 users split 50/50, a 30% lift and five covariates, two of them skewed, the test finds
  the effect in 36% of experiments. It was 9%, and 30% without adjustment.
- **What does not change:** the estimated lift, `std_err`, and continuous outcomes.
- **False positives:** at most 5.4% at a nominal 5% over the 62 simulated designs.
- **Where it does not help:** with few conversions in the smaller arm (a 10/90 split at a 1% rate)
  adjusting gives about the same power as not adjusting.
