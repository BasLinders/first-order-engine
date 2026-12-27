# the effect on the users who received the change (non-compliance)

When some assigned users never meet the change (a page they never reach, a component that does
not load), the comparison of all assigned users understates what the change does to the users
who see it. `analyze()` takes the exposure counts and reports that effect:

- `exposure=Exposure(exposed=[...], exposed_conversions=[...])`: per arm, the assigned users
  who received the change and their conversions (0 exposed in the control when it cannot
  receive the change).
- `AnalysisResult.complier_effect` (`ComplierEffect`): per challenger a `ComplierEstimate` with
  the effect on the compliers (the users exposed because of their assignment): `estimate`
  (absolute: the difference of conversion rates over the difference of exposure rates),
  `estimate_relative`, the compliers' estimated conversion rates with and without the change,
  `complier_share`, `first_stage_f`, and the delta-method `wald_se` for reference.
- The intervals `ci` and `ci_relative` invert the test of each effect at the primary's
  per-comparison level (Dunnett's across challengers), so they stay valid however few users are
  exposed. When the exposure difference is too uncertain to bound them they are (-inf, inf)
  (`ci_bounded`, `ci_relative_bounded` false), with the new diagnostic flag `weak_instrument`
  for the absolute interval and `relative_interval_unbounded` for the relative one.
- The test of no effect is the primary's test of all assigned users: `p_value` is the
  comparison's, and the decision, the recommendation and the gate to secondary metrics do not
  change.

Valid under random assignment, no effect of assignment on users who are not exposed, and nobody
exposed in the control who would not be exposed in a challenger (automatic when the control
cannot receive the change). Only with the `fixed` and `exact` methods. `AnalysisPlan` gains
`exposure` (true when the analysis is planned); an exposure analysis a plan does not declare adds
`options_changed`.
