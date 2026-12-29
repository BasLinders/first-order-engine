# a test of revenue per visitor from sums

`ContinuousMetricEngine.mean_test_from_sums` tests each challenger's mean per visitor against the
control's from sums per variant (`MeanSums`), so a revenue test needs no row-level data. It returns
one `MeanTestResult` per challenger, with the means, the difference and the relative lift with
intervals at the corrected level (Bonferroni), the p-value and a conclusion.

With the four sums of logs it takes the lognormal test of means when every variant's positive totals
look lognormal, and Welch's test otherwise; without them it is always Welch's test. `route` and
`route_reason` say which test ran and why, and `route=` fixes one in advance. `MeanSums.from_values`
builds the sums from one value per visitor, and sums that no data can produce are refused.

With unequal variants and a heavy tail that is not lognormal the test finds the smaller variant
worse too often (up to 7.6% false positives at a nominal 5% in our calibration). Split revenue tests
equally.
