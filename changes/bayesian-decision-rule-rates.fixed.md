# known error rates of the Bayesian decision rules

The calibration suite now measures how often `BayesianEngine` calls a challenger a "Strong Winner"
(`prob_beat_control` at least 0.95) when the arms do not differ. With the flat prior and arms of
equal size it does so in at most 5% of experiments. With unequal arms the smaller arm wins too
often, because the Beta prior shared by the arms pulls it further towards the prior's mean: at a 1%
base rate 8.4% with 50 and 200 visitors and 6.0% with 1,250 and 5,000. An informed prior from
`get_informed_beta_prior` does the same when the rate has moved since the history (10% after a
drift of a tenth, 80% after a third). With three challengers at least one is called a "Strong
Winner" in 11–12% of such experiments. `mc_margin` understates the Monte Carlo error under a lift
prior that the data contradict.

The risk-flags page lists the rates, and the docstrings of `BayesianEngine`, `mc_margin` and
`get_informed_beta_prior` summarise them; a fix is planned. Nothing in the code changes. Until then, plan arms of equal size for a Bayesian analysis,
especially with an informed prior.
