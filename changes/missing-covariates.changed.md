# regression adjustment keeps rows with a missing covariate value

`FrequentistEngine.run_lin_adjustment` used to leave out every row without a covariate value. It now
keeps them by default (`missing="indicator"`): the missing value is set to 0 and a "<column> missing"
indicator joins the covariates.

Who is affected: calls on data where some users have no covariate value, for example new users
without a pre-period. The same call then gives a different effect, standard error, interval and
p-value, for all the users instead of only those with a covariate value. The standard error can go
either way: there are more rows, but the covariate explains nothing for the added ones.

What to do: nothing if the effect on all users is what you want. Pass `missing="drop"` for the
earlier numbers. Re-run an earlier analysis before comparing it with a new one. Without missing
covariate values the effect, standard error and p-value are unchanged.

The same call can also return the new gating flags `covariate_imbalance` and
`covariate_leakage_suspected`, with or without missing values.
