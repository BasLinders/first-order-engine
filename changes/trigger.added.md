# triggered analysis, reported for all assigned users (dilution)

When only some assigned users reach the changed part of the product, analysing just those users
(the triggered users) gives a sharper test, but its effect is not the effect on the whole
population. `analyze()` takes the assigned users' counts and reports both:

- Pass the triggered users' counts as `visitors` and `conversions`, and
  `dilution=Dilution(visitors=[...], conversions=[...])` with every assigned user per arm. The
  primary method runs on the triggered users; the decision is that test's.
- `AnalysisResult.dilution` (`DilutedEffect`): the share triggered per arm, the chi-square test
  that it is the same in every arm (`imbalance_statistic`, `imbalance_p_value` at
  `imbalance_alpha` = 0.01), and per challenger a `DilutedEstimate`: the site-wide effect
  `estimate` (the triggered users' difference times the share triggered of the pair), its `se`
  and `ci`, `estimate_relative` (over the control's rate among all its assigned users) with a
  Fieller interval `ci_relative`, and the untriggered users' difference with its two-sided score
  test (`complement_effect`, `complement_p_value`). Intervals are at the primary's per-comparison
  level (Dunnett's across challengers), one-sided for `greater` and `less`.
- The sample-ratio check runs on the assigned users, not the triggered ones.
- New gating flag `trigger_imbalance`: the share triggered differs across arms, so the change
  moved who triggers and the triggered groups are no longer comparable; the recommendation is
  `investigate_data_quality`. New diagnostic flag `trigger_complement_effect`: the untriggered
  users differ at the primary's level, so the trigger may miss users the change reaches.
  `relative_interval_unbounded` also covers the relative site-wide interval.

Only with the `fixed` and `exact` methods. `AnalysisPlan` gains `trigger` (true when a triggered
analysis is planned); one a plan does not declare adds `options_changed`.
