# continuous tests of means no longer overstate significance when the arms' spreads differ

The Gamma route of `ContinuousMetricEngine.run_comparison_suite` (per transaction, and per visitor
as the two-part hurdle) and the count route (negative binomial) tested equal means with one
dispersion shared by all arms. When the arms' spreads differ, that misstates the variance of the
arm that differs: on lognormal data with equal means, a challenger with a heavier tail than the
control was called significant 31% of the time at a nominal 5% (200 and 50 orders), and per visitor
21% at every sample size measured, from 10,000 to 160,000 visitors; the other way round almost
never (0.5%–1.4%). On counts with unequal dispersions the rate reached 16%.

What changes:

- **Gamma route:** each arm gets its own (Pearson) dispersion, and the means are compared on the
  log scale with Welch's test: `test_statistic_name` is `"F"` (was `"Wald"`), and the post-hocs
  against the control are Welch t pairs (`statistic_name` `"t"`). The two-part breakdown's spend
  test on this route is the same test.
- **Count route:** the test of means is Welch's ANOVA on the counts (Welch t pairs against the
  control), reported as "Welch test on counts" with `test_statistic_name` `"F"` (was `"LR"`). The
  negative binomial fit still reports `dispersion_alpha`.
- A variant whose counts (or values) are all equal, for example a broken variant with zero counts,
  no longer makes Welch's test fail: the test compares the other variants against that constant
  mean.
- **Re-run analyses on these routes whose conclusion matters**, in particular where the arms
  differ in size or spread: `p_value`, `is_significant` and the post-hocs have new values.

The error that did not shrink is gone. Per visitor, with the heavier tail in a challenger with a
quarter of the control's visitors, the rate is now 12.7% at 2,000 control visitors, falling to
7.3% at 40,000 and 5.9% at 160,000, and no design falls far below 5%. On counts the rate is at
most 7.4%. Heavy tails still make every test of means reject too often when the arms are small and
differ in size or shape, and on the Gamma route also when small arms are alike (with 12-row arms
up to 31%, and 22% with equal tails): no test that uses the sample alone avoids that. The measured rates are listed under "What
no flag can catch" in the risk-flags page.
