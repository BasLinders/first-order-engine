# intervals of Boschloo's engine no longer miss too often on one side at small counts

`BoschlooEngine` reported Newcombe's hybrid score interval for `ci_diff` and a MOVER interval with
Wilson limits for `ci_relative`. At the small counts this engine is meant for, their two tails were
unequal and favoured the smaller arm: a one-sided bound missed the true difference in up to 9.9% of
experiments at a nominal 5% (20 control and 5 challenger visitors), and two-sided tails up to 4.1%
at a nominal 2.5%.

Both intervals are now exact unconditional score intervals (the tail method of Chan & Zhang 1999,
as given by Agresti & Min 2001). Each tail misses the truth at most α/2 (α for a one-sided bound)
at every pair of rates, with one small exception: the limit search can skip an accepted stretch of
parameter values narrower than its scan step, and in the designs measured a tail then missed at
most 2.52% at a nominal 2.5%. `ci_method` and `ci_relative_method` are now
`"exact_unconditional_score"`.

What changes for callers:

- **Intervals are wider**, by 1–18% at these sizes (most with a small arm), and their limits move.
  `p_value` and `is_significant` (Boschloo's test) are unchanged. The interval inverts the exact
  score test, not Boschloo's test, so in borderline cases they can still disagree.
- **`ci_relative` is always defined**: its lower limit is −100% when the challenger has no
  conversions, and its upper limit is +∞ when the control has none. `relative_interval_undefined`
  no longer comes from this engine.
- **Slower**: the intervals add about 4 s a challenger at 100 : 400 visitors and about 20 s at
  1,000 : 1,000 (the engine's cap), where Boschloo's test itself takes about 19 s.
