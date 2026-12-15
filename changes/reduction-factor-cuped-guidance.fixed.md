# no CUPED variance ratio as a reduction factor; known error rates of Lin's adjustment

The description of `ExperimentInput.reduction_factor` and the docstring of `run_synthesis` offered a
CUPED variance ratio as a value for φ. That use is wrong: `run_synthesis` tests the unadjusted
conversion counts, whose variance CUPED does not change, so a factor below 1 makes the test reject
too often. At a nominal 5% the false-positive rate is 9% at a pre-period correlation of 0.5 and 16%
at 0.7. The text now says that a φ below 1 is valid only when the variance of the tested difference
really is smaller, and `apply_cuped`'s docstring says the same. Nothing in the code changes.

If you passed a CUPED variance ratio as `reduction_factor`, rerun those analyses with
`reduction_factor=1.0`, or analyse the user-level data with `run_lin_adjustment`, which adjusts for
the pre-period covariate and tests the adjusted effect.

#### Lin's adjustment with arms of unequal size

The calibration suite now measures `run_lin_adjustment`. With arms of equal size it keeps its error
rate. With unequal arms its statistic is skewed: on conversions it rejects too often in the
direction "the smaller arm is lower" (at a nominal 5%: 19.6% with 0.5 expected conversions in the
smaller arm, 12.3% with 2.5, 7.6% with 12.5), and on heavy-tailed revenue up to 8.4%. When a variant
changes how the outcome depends on the covariate, `ci` also undercovers the effect in the
population. The docstring and the risk-flags page list the rates; a fix is planned. Until then,
plan arms of equal size for a covariate-adjusted analysis of conversions.
