# A continuous primary in `analyze()` (roadmap item A12)

Status: decided 2026-12-29; decisions in §11. **Implemented**, all three work
packages (§10): the fixed test from sums (`ContinuousMetricEngine.mean_test_from_sums`, with
`MeanSums` and `MeanTestResult`), `analyze(values=...)` with `ArmValues` for the fixed and Bayesian
methods, and the sequential methods on looks with sums. Settled during implementation:

- **The result's fields are named as the other comparisons of `analyze()`** (`variant_label`,
  `control_label`, `ci_diff`, `uplift`, `ci_relative`), not as `MeanComparison`'s, so a caller reads
  the same names for a conversion and a revenue primary.
- **`check_p_value` is reported**: the smallest p-value of the lognormality check over the arms.
- **More impossible sums are refused** than §2 lists: sums of logs that contradict each other, and
  a mean log above the log of the mean (logs of another quantity).
- **Validation**: `tests/test_mean_test_from_sums.py`; calibration module `test_mean_test_rates`
  (36 designs, 10,000 replicates, about 1½ minutes on 10 processes); R notebook 31, 1,645 checks.
- **Calibrated rates**, one challenger, both tails together, nominal 5%: on lognormal spend at most
  5.6%; on the other shapes at most 5.4% with equal arms and 7.6% with a challenger a quarter of
  the control. Any of three challengers (Bonferroni): at most 4.4% with equal arms and 7.1% with
  quarter-size challengers.
- **Direction** (§7) is the side of 0 the fixed test's interval lies on (its midpoint), and for
  the Bayesian method the posterior mean of the difference. An interval's end is not used alone:
  with simulated draws it can fall a rounding across 0 while the test rejects.
- **Without a positive control mean** the relative effect has no interval: a relative ROPE is
  `inconclusive`, a relative guardrail is refused, and the difference scale works as usual.
- **The missing-logs rule (decision 3) covers the sensitivity checks** a plan names as well.
- **Looks** also take `negative_units`, without which refunds would look like impossible sums. Each
  look's sums are checked as an arm's are. The latest look's equal the arm's `values` up to rounding
  (10⁻⁹ relative), because two queries can add the same numbers in another order.
- **The sequential methods need no sums of logs**, also under a plan: they have no route.
- **Direction and order for the sequential methods** are those of the sample means, which these
  methods compare.
- **A plan for a mean** also refuses `reduction_factor`, `history`, `exposure` and `trigger`.

## 1. Goal

`analyze()` decides on conversions only. A test planned on revenue per visitor has to call an
engine directly, and so misses the SRM check, the plan, the sensitivity checks, the ROPE, the
guardrails, the gate to the secondaries and the recommendation. FOE has the tests of means for
this (B1, B2, C1.11, C1.21); this item brings a mean per visitor into the facade.

In scope: a mean per visitor (revenue, orders, items, time) as the primary, with the methods
fixed, Bayesian, sequential and group-sequential.

Out of scope at first:

- ratios such as revenue per order: the denominator is the buyers, so the SRM check would need
  every assigned visitor next to the ratio's sums;
- the exact method, which has no test of means;
- `exposure` and `dilution`, whose formulas are for conversions;
- `reduction_factor` and covariates, which come with C3.

A call that combines these with a mean is refused.

## 2. Input

The primary is given as sums per arm; no rows are needed. The existing arguments keep their
meaning, with `conversions` the visitors with a positive value (the buyers):

```python
analyze(
    variants=["control", "new"],
    visitors=[20000, 20000],
    conversions=[1000, 1040],            # visitors who bought
    values=[
        {"sum": 51200.0, "sum_sq": 5.9e6, "sum_log": ..., "sum_log_sq": ...,
         "sum_log_cube": ..., "sum_log_fourth": ...},
        {...},
    ],
    metric="revenue_per_visitor",
)
```

| Field of `values` | Meaning | Needed |
|---|---|---|
| `sum`, `sum_sq` | sum of each visitor's total, and of its square | yes |
| `negative_units` | visitors with a negative total (refunds) | default 0 |
| `sum_log` … `sum_log_fourth` | sums of log(y), log(y)², log(y)³, log(y)⁴ over the positive totals | for the lognormal test (§4) |

These are the columns `BayesianEngine.run_mean_analysis_from_sums` takes. `sum_sq` squares each
visitor's total: a visitor who buys twice adds (y₁ + y₂)², not y₁² + y₂².

With `values` the primary is the mean, without it the conversion rate, as today. For the
sequential methods each `SequentialDataPoint` gets optional `sum` and `sum_sq`, cumulative to its
date, and the last look must equal the arm's `values`, as it must equal its counts today.

Sums that no data can produce are refused: `sum_sq` below `sum`² / (positive + negative units) beyond rounding,
more positive and negative units than visitors, or a non-zero sum with no positive or negative
units.

## 3. Result, without a breaking change

`ArmSummary` requires `conversions` and `rate`. Making them optional would change their type,
which only a major release may do. With `conversions` as the buyers both stay required and keep
their meaning, and the changes are additions:

- `ArmSummary` gets optional `total` and `mean` (`sum`, and `sum` / visitors); None for a
  conversion primary.
- `AnalysisResult` gets optional `metric_kind`; None for a conversion primary, "mean" here.
- `comparisons` gets a new model, `MeanTestResult`, for the fixed method, and the existing
  `SequentialMeanTrajectory` and `GroupSequentialMeanTrajectory`. The Bayesian method returns
  `BayesianResult`, as its engine does for means.

A program that never passes `values` never sees any of these. One that starts to must not read an
arm's `rate` as the primary: it is the conversion rate.

`MeanTestResult` has both means, the difference and the relative lift with their intervals,
`p_value`, `is_significant`, `route`, `route_reason`, `risk_flags` and `analysis_settings`. Its
intervals are at the corrected level, so that they agree with `is_significant`;
`MeanComparison`'s are uncorrected.

## 4. The fixed-horizon test

Two tests are candidates. **Welch's test** compares the sample means and assumes no shape. The
**lognormal test** (C1.11, [continuous means](../derivations/continuous-means.md)) models the share
of buyers and a lognormal spend per buyer. Welch's test errs when spend has a heavy tail and the
arms are unequal: the smaller arm often misses its rare large orders, so its mean and its variance
are both too low.

### 4.1 Measurement

Revenue per visitor, 5% buyers, equal true means, 2,000 replicates per cell, two-sided 5%. Each
entry is the share of replicates that call the challenger worse / better; nominal is 2.5 / 2.5,
with a Monte Carlo standard error of about 0.35 points per side. "Checked" uses the lognormal test
when the logs of both arms pass the normality check (D'Agostino's K² at the Šidák level), and
Welch otherwise: C1.11's rule. "Ratio" is the challenger's size over the control's.

| Spend, control / challenger | Control, ratio | Welch | Lognormal, always | Checked | Check passes |
|---|---|---|---|---|---|
| lognormal σ 1 / 1 | 10,000, 0.25 | 5.0 / 0.8 | 2.4 / 2.2 | 2.5 / 2.1 | 94% |
| lognormal σ 1.5 / 1.5 | 10,000, 0.25 | 7.4 / 0.6 | 2.5 / 2.2 | 2.9 / 2.2 | 94% |
| lognormal σ 0.75 / 1.5 | 10,000, 1 | 6.6 / 0.6 | 2.9 / 2.3 | 3.2 / 2.2 | 94% |
| lognormal σ 0.75 / 1.5 | 10,000, 0.25 | 12.2 / 0.2 | 2.3 / 2.0 | 3.4 / 2.0 | 94% |
| lognormal σ 0.75 / 1.5 | 80,000, 0.25 | 7.0 / 0.5 | 2.8 / 2.8 | 2.9 / 2.5 | 95% |
| Lomax ξ 0.3 / 0.3 | 10,000, 0.25 | 4.8 / 1.2 | 1.1 / 1.9 | 4.8 / 1.2 | 0% |
| Lomax ξ 0.2 / 0.4 | 10,000, 0.25 | 7.0 / 0.7 | 2.1 / 1.6 | 7.0 / 0.7 | 0% |
| Lomax ξ 0.2 / 0.4 | 80,000, 1 | 3.3 / 1.4 | **11.9 / 0.1** | 3.3 / 1.4 | 0% |
| gamma, shape 2 / 0.7 | 10,000, 1 | 2.6 / 2.5 | **0.0 / 97.4** | 2.6 / 2.5 | 0% |
| gamma, shape 2 / 0.7 | 80,000, 1 | 2.9 / 2.0 | **0.0 / 100** | 2.9 / 2.0 | 0% |
| 30% at one fixed price, the rest lognormal σ 1 | 10,000, 0.25 | 4.6 / 1.2 | 2.1 / 2.6 | 4.5 / 1.2 | 2% |

Power for +20% spend per buyer, 20,000 visitors per arm:

| Spend | Welch | Lognormal, always | Checked |
|---|---|---|---|
| lognormal σ 1 | 69.7% | 73.2% | 72.8% |
| lognormal σ 1.5 | 30.0% | 39.1% | 38.6% |
| Lomax ξ 0.3 | 62.3% | 45.9% | 62.3% |
| gamma, shape 2 | 92.7% | 88.6% | 92.7% |
| fixed price mix | 75.3% | 82.3% | 75.3% |

### 4.2 What follows

- **On lognormal spend the lognormal test is the better one.** It holds the level where Welch's
  rejects up to 12.4% in total, and it has more power.
- **It cannot be used unconditionally.** Where spend is not lognormal and the arms differ in
  shape, it compares two fitted means that differ although the true means are equal. More data
  makes that worse: up to 100% false positives.
- **The checked rule keeps the gain without that failure.** It follows the lognormal test where the
  check passes, and equals Welch's test in the cells that break the lognormal one.
- **The rule can be planned.** It is fixed before the data, reads each arm's shape and not the
  difference between the arms, and its error rates above are those of the whole procedure, check
  included.

### 4.3 What stays unsolved

A heavy tail that is not lognormal, with unequal arms, keeps Welch's error: 7.7% in total in the
worst such cell above. In C1.11's evidence, which includes controls of 2,000 visitors, the checked
rule reached 8.8% on Lomax data and 6.6% on lognormal data. No correction computed from the sample
repairs this, and a flag on the sample's skewness misses the replicates that go wrong
([continuous means](../derivations/continuous-means.md) §3.3, §4.3). Equal arms limit it: with
equal arms Welch's test stayed at or below 5.5% in every non-lognormal cell. Equal arms do not
cure lognormal arms of different spread (7.2% at 10,000 per arm), but there the checked rule does.

## 5. Which test runs

`FixedOptions` and `BayesianOptions` get an optional `route`, with the values the Bayesian engine
has:

| `route` | Test |
|---|---|
| None (default) | the checked rule of §4 |
| `normal` | Welch's test; the normal model in the Bayesian method |
| `lognormal` | the lognormal test; refused with negative totals |

- One route holds for the whole analysis: every arm must pass the check.
- Without the log sums there is no check, so None means Welch's test, and `route_reason` says so.
  **Under a plan that leaves `route` at None this is refused.** Otherwise leaving out four columns
  after seeing the data would choose the test. The plan can say `route="normal"` instead.
- `route` with a conversion primary is refused.

The sequential and group-sequential tests use Welch's variance and have no lognormal version. The
lognormal test at every look would need its own derivation: the route could change between looks,
and its draws are not the running sum the boundaries assume. Their measured false positives at a
nominal 5% ([sequential means](../derivations/sequential-means.md) §7.1), largest rate over the
volumes of 200 to 10,000 control visitors a day:

| Arms and tails | Mixture test | Group-sequential |
|---|---|---|
| equal arms, equal lognormal tails or Lomax | 2.7% | 5.8% |
| equal arms, lognormal σ 0.75 and 1.5 | 7.6% | 10.6% |
| challenger a quarter of the control, with the heavier tail | 27.8% | 26.2% |

So a sequential revenue test should split equally, and the documentation of both methods will say
so. A lognormal sequential test is a possible later item.

## 6. Several challengers

The fixed method corrects conversions with Dunnett's test (C2.1). For means it is
Bonferroni. It is valid whatever the correlation, works for both routes, and is what FOE's
continuous engine uses. Dunnett's gain is small. Critical values at 5% with equal arms:

| Challengers | Dunnett | Bonferroni |
|---|---|---|
| 2 | 2.212 | 2.241 |
| 3 | 2.349 | 2.394 |
| 5 | 2.511 | 2.576 |

Holm's step-down procedure is also valid whatever the correlation and never rejects less than
Bonferroni. Two things count against it here:

- **It does not find a first effect more often.** Its first step is Bonferroni's: the smallest
  p-value against alpha / k. It gains only once one challenger is significant, for the others: with
  three challengers and p-values 0.001, 0.02 and 0.5, Bonferroni (0.0167) rejects one and Holm
  (0.025 at the second step) two.
- **It has no simple matching interval.** Each challenger's level depends on the other p-values, so
  an interval at one fixed level can contain 0 for a challenger Holm calls significant. The ROPE
  reads those intervals, and the sensitivity checks read one level for all challengers.

The sequential methods keep their engines' corrections (Bonferroni and Šidák).

## 7. The rest of the facade

- **SRM**: on visitors, unchanged.
- **Recommendation**: the same rules on the new comparisons. Direction and the order among winners
  come from the comparison's own estimate, not from `ArmSummary`: the lognormal test's means are
  the model's and can order the arms differently from the sample means. Decisions on conversions
  do not change, so `rule_version` stays "4".
- **Sensitivity checks**: fixed and Bayesian for each other; exact is refused. Both use the same
  route rule, so agreement between them does not test the lognormal model.
- **ROPE**: absolute, in the metric's unit, or relative.
- **Secondaries and guardrails**: unchanged. The serial gate opens on the mean's significance.
  Conversion rate is a natural secondary, but the caller has to name it: adding it unasked would
  add a comparison nobody planned.
- **`to_arrays()`**: the new models' numeric fields, by the existing rule.
- **`input_hash`**: over visitors, conversions and the `values` columns. The hash of a conversion
  primary does not change.

## 8. The plan

`AnalysisPlan` gets an optional `metric_kind` ("mean"; None is a conversion rate), and `route`
through its options. None is left out of the hash, so existing plans keep theirs.

- A plan for a mean with a call without `values`, or the reverse, is refused: the data are not of
  the planned metric.
- A different `route` is `options_changed`, as for any option.
- `mde` is an absolute difference in the metric's unit, and tau = mde² holds as today. For
  €2.50 per visitor and an MDE of 4%, `mde` is 0.10 and tau is 0.01.

## 9. Validation

- **Facade against engines**: sequential, group-sequential and Bayesian results equal the engines'
  on the same sums. The fixed test from sums equals `ContinuousMetricEngine` on the rows for
  Welch, and to Monte Carlo error for the lognormal route.
- **Calibration**: the cells of §4.1 as a module, with one and three challengers. Cells where
  Welch's error is known are recorded as such, not left out. Minutes at most.
- **R notebook**: Welch from sums against base R, and an independent version of the lognormal test
  and its check.
- **Compatibility**: results and plans saved by 3.9.0 load, and plans keep their hash.
- **Property tests**: a change of currency (with `mde` and the ROPE converted) scales the absolute
  numbers and leaves p-values and relative intervals as they are, to Monte Carlo error on the
  lognormal route; renaming the arms changes nothing.

## 10. Work packages

1. The fixed test from sums: `MeanTestResult`, `route`, calibration, R notebook.
2. `analyze(values=...)` for fixed and Bayesian: result, recommendation, sensitivity, ROPE,
   secondaries and guardrails, plan.
3. The sequential methods: looks with sums.

Each is a pull request. All are additions, so a minor release can carry them.

## 11. Decisions

1. **Input.** `values` next to the existing arguments, `conversions` as the buyers (§2, §3).
   Alternative: a separate `analyze_mean()` with its own result, which repeats the facade and
   splits what a caller has to read.
2. **The fixed test is the checked rule**, and the plan can fix either route (§4, §5).
   Alternatives: Welch always, simpler, with the error and lower power of §4.1 on lognormal spend;
   the lognormal test always, ruled out by its false positives.
3. **Missing log sums.** Welch's test, stated in the result; refused under a plan that leaves the
   route open (§5). Alternative: always refuse, which asks every caller for four more columns or
   an explicit route.
4. **Unequal arms.** Documentation only (§4.3, §5). Alternative: a diagnostic flag whenever the
   expected split is unequal and Welch's variance is used. It depends on the design and not on the
   data, so it avoids the skewness flag's fault, but it would also appear on every unequal test
   where Welch's test is fine.
5. **Correction across challengers.** Bonferroni (§6). Alternatives: Holm, which finds more after a
   first significant challenger but has no simple matching interval; Dunnett with the correlations
   of unequal variances, which needs its own calibration and does not cover the lognormal route.
6. **Direction and order from the comparison**, not from the arm summaries (§7).
7. **A mismatch in the kind of metric between plan and call is refused** (§8). Alternative: a flag,
   as for other deviations.
8. **Scope**: mean per visitor, four methods; ratios, exposure, dilution and covariates later (§1).
