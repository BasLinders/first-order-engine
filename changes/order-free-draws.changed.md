# seeded Monte Carlo results no longer depend on the order or names of the arms

The Bayesian engine (`run_probability_analysis`, `simulate_uplift_distributions`,
`run_monetary_projection`, and `analyze(method="bayesian")`) and the lognormal test of means of
the continuous engine drew from one seeded generator, arm after arm. Reordering the challengers,
or renaming arms so that their sorted order changed, handed the draws to other arms, and seeded
results moved within their Monte Carlo error (up to 0.0004 in `prob_beat_control`, 0.0005 in a
lognormal p-value).

Each arm now draws from its own stream, keyed by the seed and the arm's own data (visitors and
conversions; for the lognormal test, its values). An arm draws the same values wherever it
stands and whatever it is called, so equivalent calls give identical results. Two arms with
identical data still draw independently; reordering those two swaps their draws.

**What to expect:** the same seed and the same data still give the same result, call after call.
A seed now gives other draws than in earlier versions, so seeded results move within their Monte
Carlo error once. Stored results reproduced with an old seed will differ by that much.
