# ratio metrics per transaction with the delta method

`ContinuousMetricConfig` gains `unit_col`, the column with the randomisation unit's id (the user
id of the experiment export). Per transaction, `run_comparison_suite` then tests the ratio of
totals per variant (total revenue over total orders, i.e. average order value) with the delta
method, which takes the buyer as the unit: a buyer's orders are correlated, and the order-level
tests take them as independent. Without it, with repeat buyers whose spending differs, the
order-level tests rejected in up to 35% of experiments at a nominal 5%; with it, each tail stays
within 1.8–3.0% from 50 buyers a variant (tables in `docs/risk-flags.md`).

- The result's `test_name` is "Delta-method test of ratio of totals". `summary_stats` holds per
  variant the ratio, its standard error, the units with orders and the orders.
- Two variants: a z test of the difference. With `control_label`, `mean_comparisons` (method
  "delta") holds the difference with its interval and Fieller's interval for the relative lift;
  `relative_interval_unbounded` when that interval is the whole line.
- Three or more variants need `control_label`: each is tested against the control with a
  Bonferroni adjustment (`posthoc_results`), and the global p-value is the smallest adjusted one.
- The ratio test replaces both routes per transaction, also with `approach="gamma"`.
- Per visitor, `unit_col` sums each unit's rows first (a missing value counts as 0), and the
  chosen route runs on one row per unit.
- Rows without a unit id, a unit in two variants, or fewer than 2 units with orders in a variant
  are refused with a `ValueError`. `insufficient_variance` when every unit has the same ratio.
- `ContinuousMetricEngine.ratio_test_from_sums` gives the same test from six sums per variant
  (`RatioSums`, new schema `RatioSums.json`), without the rows.
- `analysis_settings` echoes `unit_col`, and the input hash covers the unit ids when it is set.
