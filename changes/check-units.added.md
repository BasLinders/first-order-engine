# check an experiment's rows for units in several variants

`foe.analysis.check_units(rows, unit_col, variant_col, outcome_cols=...)` returns a `UnitCheck`: rows
and units per variant, the units seen per combination of variants, units with several rows, rows
without a unit id, and per outcome column a test of whether it is missing equally often in every
variant. It takes a DataFrame from any source and removes nothing.

New flags: `blank_outcome_imbalance` (gating), `cross_arm_units`, `duplicate_units` (with
`one_row_per_unit=True`) and `blank_unit_ids`. Name only outcome columns in which a missing value
means unknown: where it means that nothing happened, such as revenue without an order, a real effect
is reported as a fault.
