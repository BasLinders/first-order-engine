# known error rates of the Bayesian decision rules

The calibration suite now measures how often `BayesianEngine` calls a challenger a "Strong Winner"
(`prob_beat_control` at least 0.95) when the arms do not differ. With the flat prior and arms of
equal size it did so in at most 5% of experiments. With unequal arms the smaller arm won too
often, because the Beta prior shared by the arms pulls it further towards the prior's mean: at a 1%
base rate 8.4% with 50 and 200 visitors and 6.0% with 1,250 and 5,000. An informed prior from
`get_informed_beta_prior` did the same when the rate had moved since the history (10% after a
drift of a tenth, 80% after a third). These two are fixed in this release (see "the Bayesian engine
ties the arms together"). With three challengers at least one is called a "Strong Winner" in about
11% of such experiments, as there is no multiplicity correction.

The risk-flags page lists the rates, and the docstrings of `BayesianEngine` and `mc_margin`
summarise them.
