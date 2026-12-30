# find users in several variants from counts

`foe.analysis.check_unit_counts(seen)` is `check_units` for the units in several variants, from the
number of units per combination of variants (`VariantsSeen`) instead of the rows. Any warehouse can
supply those with one grouped query.

`DataEngine.extract_variants_seen(UnitExtractionParams(...))` runs that query for GA4 in BigQuery and
returns the records. The existing exports keep each user's first exposure and do not show users who
saw several variants. It is a scan of its own; the existing exports do not change.
