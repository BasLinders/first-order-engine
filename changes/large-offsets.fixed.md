# precision at large values, an error for values that overflow, and probabilities above 1

Continuous metrics whose values sit far from zero (timestamps, cumulative totals, amounts in
small units) lost digits in some results, and values near 10²⁰⁰ failed inside the result instead
of with a clear error.

- **ANOVA and post-hoc tests** (`ContinuousMetricEngine`): group means are now taken after the
  pooled mean is subtracted. Adding a constant to every value moved F and its p-value by 1.5e-6
  at an offset of 10⁹ and 1.5e-3 at 10¹² (spread 10); now 1.1e-8 and 1.9e-5, the rounding of
  the inputs themselves. Welch's ANOVA, Tukey's HSD, Games-Howell, Welch against control and
  eta squared use the same means.
- **Lin's adjustment** (`run_lin_adjustment`): a continuous outcome is fit around its mean. At an
  outcome offset of 10¹² the p-value moved from 0.0002 to 0.0005; it now moves by about 4e-5.
  Lifts and intervals are unchanged where they were already precise.
- **Overflow:** continuous values whose sum of squares overflows (around 10¹⁵⁴ and above), or
  infinite values, now raise a `ValueError` that asks for a larger unit, in the continuous
  engine and in Lin's adjustment.
- **Bayesian probabilities:** `prob_being_best` (and the monetary projection's
  `prob_best_overall`) could exceed 1 by rounding at very large counts (1.0000000000000013 at
  10¹² visitors); they are now kept within [0, 1].

Results change only where they were wrong in the sixth digit or worse.
