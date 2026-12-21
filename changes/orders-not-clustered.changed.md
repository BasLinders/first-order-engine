# per-transaction results without a unit column carry orders_not_clustered

`run_comparison_suite` per transaction without `unit_col` now adds the new diagnostic flag
`orders_not_clustered` to `risk_flags`: it takes every order row as an independent unit, which
holds only when buyers' orders are unrelated. The p-values and every other number are unchanged.
Code that expects an empty `risk_flags` on such results sees the new code; pass `unit_col` to get
the test that allows for repeat buyers, or treat the flag as a notice.
