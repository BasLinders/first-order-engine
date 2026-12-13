# one-sided group-sequential tests

`GSDEngine.process_test_trajectory` takes `alternative` (`two-sided`, the default, `greater` or
`less`), for the common question "is the variant better?". A one-sided test spends the
one-sided function at alpha and rejects when z ≥ `marginal_z_bound` (`greater`) or
z ≤ −`marginal_z_bound` (`less`). `GSDEngine.lan_demets_alpha_spent` takes the same argument.
