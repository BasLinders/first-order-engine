# every result is a model: row results and trajectories

The five results that were plain dicts, and the two that were DataFrames, are now Pydantic models
with JSON schemas, like every other FOE result. See "Migrating from 2.x to 3.0" in
`docs/stability.md` for the full mapping.

#### Row results

`run_lin_adjustment`, `SRMEngine.calculate_chi_squared`, `SRMEngine.diagnose_segments`,
`run_interaction_analysis` and `screen_pairwise_interactions` return `LinAdjustmentRow`,
`SrmCheck`, `SrmSegmentRow`, `InteractionTerm` and `InteractionScreenTerm` models. The field names
are the old keys, and the JSON is unchanged. Read `row.p_value` instead of `row["p_value"]`, and
serialize with `foe.schemas.to_json` instead of `json.dumps`. `analysis_settings` is an
`AnalysisSettings` model, and `risk_flags` holds `RiskFlag` values, which compare equal to their
codes.

#### Trajectories

`SequentialEngine.process_test_trajectory` and `GSDEngine.process_test_trajectory` return one
`SequentialTrajectory` or `GroupSequentialTrajectory` per challenger, with one look per date,
instead of one DataFrame for all challengers. `to_frame()` and `to_arrays()` give a challenger's
looks as a DataFrame or as NumPy arrays, and `final` gives the last look. Renamed fields:

| 2.x column | 3.0 field |
|---|---|
| `visitors_var`, `conversions_var` | `visitors`, `conversions` |
| `visitors_ctrl`, `conversions_ctrl` | `control_visitors`, `control_conversions` |
| `info_fraction_t` | `information_fraction` |
| `marginal_z_bound` | `z_bound` |
| `max_visitors` (on every row) | `analysis_settings.max_visitors` |

Both trajectories now carry `analysis_settings`: alpha before and after correction (Bonferroni for
the sequential test, Šidák for the group-sequential test), τ, the type II error, the visitor cap,
the spending function, the one-sample baseline, `input_hash`, and a `look_id` you can pass in. Input
that used to give an empty DataFrame (no rows, no challenger, no control rows, `max_visitors <= 0`)
raises `ValueError`. `VizEngine.get_sequential_chart_data` takes the list of trajectories, and
`get_interaction_forest_plot` the list of `InteractionTerm` models. `GSDSpendingMethod` moved to
`foe.core.models`; `foe.sequential` still exports it.
