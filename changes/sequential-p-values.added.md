# p-values and confidence intervals that stay valid after repeated looks

The sequential tests now report p-values and confidence intervals that hold however often the
caller looks, so the fixed-horizon numbers of the counts so far (which are wrong after repeated
looks) are no longer needed.

- mSPRT (`SequentialEngine.process_test_trajectory`): each `SequentialLook` gains
  `always_valid_p_value`, the running minimum of 1/Λ, and the always-valid interval for the
  difference, `ci_diff_low` and `ci_diff_high` (the likelihood ratio inverted at the restricted
  rates, intersected over the looks). With a fixed baseline (one sample) the interval is for the
  rate minus the baseline.
- Group-sequential (`GSDEngine`): `GroupSequentialTrajectory` gains `repeated_p_value`, the
  smallest α at which the boundaries would have stopped the test, at the stopping look or else
  the last look. Each `GroupSequentialLook` gains the repeated interval for the difference
  (`ci_diff_low`, `ci_diff_high`) and the relative lift (`ci_relative_low`, `ci_relative_high`),
  from the skewness-corrected score at that look's boundary; one-sided tests leave the other end
  infinite, and rows after the stop repeat the stopping look's interval.
- Each p-value is at or below its level exactly when the test crosses, and each interval then
  excludes 0. The p-values are unadjusted: with several challengers compare them with the
  per-comparison level.
- Calibration: false-positive rates at or below the level at 0.001, 0.01, 0.1 and 0.2 for both
  p-values; non-coverage over all looks at most 2.1% (mSPRT) and 5.3% (group-sequential) at a
  nominal 5%.
- `EvidenceKind` gains `always_valid_p_value` and `repeated_p_value`. The recommendation cites
  them, with the intervals, as evidence and gives the p-value in its rationale; actions are
  unchanged.
- The new fields are optional: results saved before them still load, and `to_arrays` gives NaN.
