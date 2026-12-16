# conclusion texts state what the result shows, in every engine

Every `conclusion` was checked against the fields of its result, and reworded where it said more
than they do. Each text now states the test's result and quotes the numbers. It names no action
("roll out", "discard", "safe", "do not deploy"), and it never reads a non-significant result as
"no effect". If you match on the text, switch to the fields (`is_significant`, `prob_beat_control`,
`risk_flags`), as [stability](docs/stability.md) advises.

What changes:

- **Bayesian** (`run_probability_analysis`, `run_monetary_projection`): "Strong Winner" becomes
  "Likely better (P ≥ 95%)", "Clear Loser" becomes "Likely worse (P ≤ 10%)", and "Asymmetric Bet"
  is gone: those results are "Inconclusive". The thresholds are unchanged. Every text says the
  probability holds "under the priors used", and with several challengers that the probabilities
  are not corrected for multiplicity. The monetary texts quote the expected gain and the expected
  loss. A probability prints as "> 99.9%" or "< 0.1%", never "100.0%" or "0.0%".
- **Fixed-horizon z-test and Boschloo**: "Significant positive / negative difference" (was
  "Significant Positive / Negative Impact … clear winner … You can confidently roll this out") and
  "Inconclusive" (was "Inconclusive / Flat"). Both quote the interval for the difference, or its
  bound for a one-sided test. With a false-positive risk, the text quotes it without a verdict.
  `generate_conclusion_statement` and `BoschlooEngine.generate_conclusion_statement` take optional
  `ci_diff` and `alpha`.
- **Non-inferiority**: "Non-inferiority shown / not shown", quoting the one-sided lower bound and
  the margin.
- **mSPRT**: "Significant gain" and "Significant loss" (were "Winner Declared" and "Significant
  Loss"); the test "can stop here with its error rate kept". The trajectory's status values are
  unchanged.
- **Continuous metrics**: "Significant difference in mean …" (was "Significant Variance Detected")
  and "Inconclusive" (was "No Significant Difference … performs similarly across all groups").
- **Behavioural (Welch)**: "Significant positive / negative difference" and "Inconclusive"; a
  non-significant lift is no longer called "likely due to random chance".
- **Interaction**: the terms are on the log-odds scale of the logistic model, and the texts say so
  and quote the coefficient and p-value (q-value on the pairwise screen; new `p_label` argument).
  The labels are "Significant positive / negative effect", "Inconclusive", "No significant
  interaction", and "Positive / Negative interaction". They were "… Independent Effect", "Flat",
  "Independent … safe to run them concurrently", and "Synergy Detected" / "Clash/Cannibalization"
  with deployment advice.
- **SRM**: a pass reads "No sample ratio mismatch detected" (was "PASS … It is safe to proceed").
  A mismatch says to wait "until the cause of the mismatch is found" (was "the tracking or routing
  bug").
- **Pretest and forecasts**: the power text no longer advises; forecast texts say that their totals
  are sums of the per-period forecasts, whose intervals are per period.
- p-values print as "p = 0.0123" or "p < 0.0001".

#### How the reported probabilities hold up

`prob_beat_control` and `prob_being_best` are calibrated under the priors used. When your
experiments' true effects are much smaller than the lift prior allows, they are overconfident.
With true lifts of about ±2% and 5,000 visitors an arm, reports of 95% or more are right in only
about 66% of experiments under the default prior. The risk-flags page has the table.
