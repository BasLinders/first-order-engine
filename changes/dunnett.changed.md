# Dunnett's test replaces Šidák across challengers in the fixed-horizon test

With three or more variants, the fixed-horizon score test (`FrequentistEngine.run_synthesis`,
and `analyze()` with the fixed method), Lin's regression adjustment (`run_lin_adjustment`) and
decision risk (`assess_result_risk`) now set the per-comparison level by Dunnett's single-step
test instead of Šidák's correction. Every challenger is compared with the same control, so the
comparisons are positively correlated; Šidák ignores that and holds the family's error below
its level (4.4% instead of 5% with four equal arms). Dunnett's test uses the correlation, which
follows from the arms' sizes, and holds the family's error at the level.

What changes for the same call:

- `analysis_settings.alpha_per_comparison` is slightly larger (0.0146 instead of 0.0127 with four
  equal challengers at 5%), and `analysis_settings.correction` is `"dunnett"`, a new value of
  `Correction`;
- intervals are at one minus that level, and are Dunnett's simultaneous intervals, a little
  narrower than before;
- a comparison near the old threshold can become significant, and the power at a planned effect
  is up to about two points higher.

With two variants nothing changes. The exact test (`BoschlooEngine`) and the group-sequential
tests keep Šidák, and the mixture sequential test and the continuous engine keep Bonferroni.
The new `apply_dunnett(alpha, sizes, alternative)` in `foe.frequentist` gives the level for
planned or observed arm sizes; `apply_sidak` stays.

The pre-test planner follows the analysis. With three or more variants, the conversion-metric
planner (`calculate_fixed_sample_size`, `calculate_mde_table`, and `calculate_mde_from_forecast`
without `kpi_cv`) now plans at Dunnett's level for equal arms, so planned sample sizes are slightly
smaller (about 2% with two equal challengers and 3% with four, at 5% and 80% power). The continuous planner keeps Bonferroni's
level, as the continuous engine does. `get_z_alpha` in `foe.pretest.core` gains `allocation` and
`correction` (`"dunnett"`, the default, or `"bonferroni"`).
