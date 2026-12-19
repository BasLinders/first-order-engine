# sample size from the tail of historical data

`PretestEngine.calculate_tail_sample_size` plans the smallest experiment at which each tail of
Welch's test of means stays near its nominal level on a skewed metric (revenue, order value).
When the arms differ in size, the skewness of the metric makes one tail reject too often and the
other too rarely. The size comes from the first-order Edgeworth term of Welch's statistic, with
both arms having the metric's distribution. With equal arms that term is zero, and the planner
returns 0: the power calculation sets the size.

- Pass the skewness (`skewness=`, for example computed over a long history in SQL) or the
  historical values themselves (`history=`, per visitor with the zeros, or per transaction).
- `allocation` gives each challenger's size relative to the control, one ratio for all or one
  per challenger. `tail_tolerance` is the allowed error per tail as a share of its nominal level
  (default 0.2: a 2.5% tail between 2% and 3%).
- Pass a result of `calculate_fixed_sample_size_continuous` as `power_plan` to get the larger of
  the two sizes and which requirement binds.
- The size is first order: in the calibration cells the tail error at the planned size reached
  up to 1.3 times the tolerance.
- A skewness estimated from a history is low for a heavy-tailed metric until the history has
  drawn the tail, so the size is then a lower bound. `growth_ratio` compares the size from the
  whole history with the size from its first tenth.
- `PretestEngine.sample_skewness` and `skewness_growth_ratio` are available on their own.

`calculate_fixed_sample_size_continuous` takes a new `allocation` option (default 1, which
leaves its results unchanged) and returns `n_control`, `n_per_challenger` and `allocation`. With
an unequal split, `n_per_variant` is the control's size and `total_n` adds the challengers' sizes.
