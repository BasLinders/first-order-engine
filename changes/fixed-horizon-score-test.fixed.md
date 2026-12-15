# the fixed-horizon z-test no longer overstates significance with unequal arms

`FrequentistEngine.run_synthesis` compared conversion rates with a Wald z-test on the unpooled
standard error. With unequal arms that statistic is skewed: the direction against the arm with
less traffic was called significant too often. At a nominal 5%, with a challenger getting a
quarter of the control's traffic, a one-sided "less" test came out significant 7.4% of the time
when the rates were equal and the smaller arm expected 12.5 conversions, and 6.1% with 50
expected conversions; two-sided up to 10%. `ci_diff` and `ci_relative` missed the true value on
the same side.

The test is now the skewness-corrected score test (Laud 2017), the statistic group-sequential
tests switched to in this release, and `ci_diff` and `ci_relative` are the intervals that invert
it (Laud 2017, Appendix A.1 and A.2). Both directions now keep the significance level with unequal
arms, and the intervals still exclude zero exactly when `is_significant` is true.

What changes in the output:

- **Re-run fixed-horizon analyses with uneven traffic splits.** `p_value`, `is_significant`,
  `ci_diff` and `ci_relative` have new values; with equal arms the changes are small, with
  unequal arms and few conversions they can change the decision.
- `ci_relative_method` is `"scas"` for `run_synthesis` (it was `"fieller"`, or
  `"mover_wilson_log"` when both arms were at 0% or 100%). `run_lin_adjustment` still reports
  `"fieller"`.
- `ci_relative` is now reported when the challenger has no conversions (lower limit −100%), and
  it is bounded whenever the control has a conversion, so `run_synthesis` no longer raises
  `relative_interval_undefined` or `relative_interval_unbounded`.
- `standard_error` is unchanged: the unpooled standard error of the difference, now described as
  a description of the estimate; the test does not divide by it.
- With both arms at 0% or 100% the test and intervals no longer switch method; `warning` is
  reworded and `insufficient_variance` is still raised.

With about two expected conversions in the smaller arm the rate can still sit slightly above the
level (up to 5.8% at 5%); such results carry `sparse_conversions`, and `BoschlooEngine` is exact.
Sample-size and power planning still size for the Wald approximation of the test.
