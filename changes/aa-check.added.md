# check an A/A test in one call

`foe.analysis.aa_check(rows, variant_col, metrics, unit_col)` reads the rows of an A/A test, two
identical variants run by the testing tool, or with `period="pre_period"` those from before an
experiment. The `AACheck` it returns holds:

- `status`: `problem_found` for a fault in the setup (a sample ratio mismatch, values missing more often
  in one variant, or, in an A/A test, users in several variants), `difference_found` when only a metric
  differs, which chance does in 5% of correct setups, or `no_problem_found`;
- `units`, the result of `check_units`, and `srm`, the sample ratio check;
- `smallest_detectable_loss`, the smallest share of one variant's users whose loss would be found with
  80% power;
- `metrics`, every metric per user against the control, with Holm's correction;
- with `resamples=2000`, `resampling`: how often the test on each metric finds a difference when the
  users are assigned at random. `resample_per="row"` shows the same for a test that takes orders as
  independent.

Name the metrics in which a missing value means that nothing happened, such as revenue without an order,
in `zero_if_missing`. New diagnostic flag: `resampled_rate_above_alpha`.
