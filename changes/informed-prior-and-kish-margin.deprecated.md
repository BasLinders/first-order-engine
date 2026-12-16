# `get_informed_beta_prior` and `mc_margin(p, ess)`

`get_informed_beta_prior` warns that it is deprecated: its prior, given as `beta_prior`, is shared
by the arms and favours one of them when the rate has drifted from the history. Pass
`history=History(conversions, visitors, weight)` to the engine instead. `mc_margin(p, ess)` warns
too: pass `mc_margin(se=result.prob_beat_control_mc_se)`. Both will be removed in the next major
version.
