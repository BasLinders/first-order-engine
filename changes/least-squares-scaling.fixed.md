# least squares keeps its digits on badly scaled covariates

The least-squares fit behind Lin's adjustment (`run_lin_adjustment`) now scales each column of
the design matrix to unit length before solving. Before, a design whose columns differed in size
by many orders lost digits: about 6 correct digits where the inputs allow 13, on a quadratic in a
covariate near 10⁶. A column below 10⁻¹⁵ of the largest could also be dropped without notice, and
its coefficient came back as 0. Typical analyses are unaffected: Lin's adjustment centres its
covariates, and with a covariate near 10⁶ its treatment effect agreed to 11 digits before the
change. Results move only at the level of rounding. A column whose length is at most 10⁻¹⁵ of
the longest is still treated as zero.
