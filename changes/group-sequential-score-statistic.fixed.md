# group-sequential tests no longer overstate significance with unequal arms or in one-sample tests

`GSDEngine.process_test_trajectory` compared the boundaries with a z-score whose distribution is
skewed for conversion rates far from 50% at small counts. Two cases overstated significance: a
one-sided test in favour of a challenger with less traffic than the control (up to 12% false
positives at a nominal 5% with a 1:4 split and three challengers, 9% with one challenger), and a
one-sample test against `baseline_cr` (up to 11%). In both, the opposite direction was too strict.

The test statistic is now the skewness-corrected score (Laud 2017, following Gart & Nam 1990),
reported in `z_score`. One-sided tests with uneven traffic splits now keep their false-positive
rate at the nominal level, and one-sample tests hit it on average. The boundaries are unchanged.

What changes for callers:

- **Re-run one-sided group-sequential analyses with uneven traffic splits, and one-sample
  analyses.** Their `z_score` and `status` can change.
- With equal arms the correction is zero. `z_score` then differs only by the factor
  √((N − 1)/N), with N the visitors of both arms: 0.05% at 1,000 visitors.
- Trajectories now carry `sparse_conversions` in `risk_flags` when, at the last look, an arm has
  fewer than 5 conversions or 5 non-conversions.
- One limit remains for one-sample tests with few expected conversions. Counts are whole
  numbers, so the false-positive rate swings around the nominal level as the sample size changes,
  in both directions. With four looks at a nominal 5%, the highest rate over the sample sizes
  checked is 6.6% when 10 to 40 conversions are expected over the whole test, 6.0% for 40 to 100,
  5.5% for 100 to 300 and 5.3% for 300 to 1,000.
