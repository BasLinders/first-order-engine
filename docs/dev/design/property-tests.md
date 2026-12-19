# Property-based tests (roadmap item C1.4)

Status: **implemented 2026-12-18**; decisions in §9. Settled during implementation:

- **Where the tests live.** `tests/properties/test_property_<family>.py`, thirteen modules (the
  families of §8), with the shared strategies and checks in `tests/properties/_strategies.py`.
  The prefix keeps their names apart from `tests/test_<engine>.py`, which the default import
  mode needs. 206 tests and one strict expected failure, about 32 s in the default suite,
  forecasting included (8 s), so it needs no CI job of its own. `HYPOTHESIS_PROFILE=explore`
  runs 300 examples where a test sets no count of its own (about 80 s).
- **Centring (decision 4).** Means are taken after the pooled mean is subtracted
  (`oneway.centred_means`), in the ANOVA and every post-hoc test; variances stay on the raw
  values. Centring the values themselves gave a constant arm a variance of rounding size and
  sent the count route the wrong way. Lin's adjustment fits a continuous outcome around its
  mean. Measured: ANOVA 1.1e-8 at an offset of 10⁹ and 1.9e-5 at 10¹² (the floor); Lin with the
  outcome shifted 2.6e-8 and 3.8e-5. A covariate shifted by 10¹² moves Lin's p-value by up to
  1.6e-4 against an input-rounding floor of 5.5e-5 in the worst draw, so the tests allow 1e-3 at
  10¹² for both shifts.
- **Overflow (decision 5)** is `check_float_range` in `foe/core/validators.py`, run in
  `validate_continuous_data` and on Lin's outcome and covariate.
- **Per-arm streams (§5).** Bayesian: `SeedSequence([seed, visitors, conversions, k, stream])`,
  stream 0 for the posteriors and 1 for the monetary projection's AOV draws, so the two never
  share draws. `prob_being_best` and the projection's `prob_best_overall` are clipped to [0, 1]:
  the weighted shares summed to 1.0000000000000013 at 10¹² visitors. Lognormal route as in §5.
  Scaling the values changes the lognormal key, so on that route the scale property holds within
  Monte Carlo error (five standard errors); renaming and shuffling stay exact.
- **What is not a property.** Counting non-conversions is no symmetry of the Bayesian engine:
  its lift prior is on the log ratio of the rates. Adding a constant is no symmetry of the
  lognormal family: normal data that fail the normality check by chance go to the lognormal
  check, where log(100 + x) and log(10⁹ + x) differ in shape, so the shift test skips draws routed
  there. The SRM statistic is a sum over arms, so permuting arms holds to 1e-12, not exactly.
- **Score intervals with very unequal arms** (found by the swap property; a small fix).
  `score_interval_difference` was not mirrored when swapping arms or counting non-conversions:
  limits differed by up to 0.1 at arm sizes 1 : 1,000 (387 of 2,400 draws over 1e-8). Three
  causes: the cubic for the restricted MLE was solved for arm 2 and arm 1's rate followed by
  adding θ, which loses its digits when arm 1 is the small arm (0 of 1 against 361 of 187,329:
  lower limit off by 1e-3 relative); the root search evaluated Z at θ = ±(1 − 10⁻¹²), where a
  restricted rate sits within 10⁻¹² of 0 or 1 and Z is noise (11 of 861 against 13 of 13: lower
  limit −1 for −0.99324); and rates near 1 lose digits in p(1 − p). Now Z is computed with the
  cubic solved for the smaller arm (Z(x₁, n₁, x₂, n₂, θ) = −Z(x₂, n₂, x₁, n₁, −θ)), the closed
  form is polished by Newton steps, the search starts from the observed difference and steps
  out towards the end (a limit is −1 or 1 only where S vanishes there: 0/n₁ against n₂/n₂, or
  the reverse), and data with more conversions than non-conversions are evaluated on their
  complement. Limits match a 60-digit reference to 1e-10 and mirror to 6e-12 at every arm ratio
  up to 1 : 10,000.
- **Lin with an arm fit exactly** (two rows or fewer) keeps its documented NaN standard error,
  p-value and interval; the degenerate test checks that contract instead of `assert_sane`.
- **Small fixes found by the other modules** (each a few lines, none a roadmap item):
  `run_welch_inference` gave a NaN p-value for two groups constant at the same value (now 1)
  and for an arm with one value (now its `error` result); `calculate_fixed_sample_size` failed or
  returned 1 visitor for a target rate above 1 and overflowed at power 0 or 1 (now the
  invalid-input result, also for alpha outside (0, 1) and in the continuous planners);
  `calculate_power_binomial` gave NaN at a baseline of 1; `ForecastingEngine.fit` raised a
  `KeyError` when the cross-validation met a day with value 0 (MAPE undefined; now no CV
  metrics); `VizEngine`'s forest plot failed on `uplift` None, and its z curve and power curve
  drew NaN for an undefined standard error and a control rate of 0.
- **SQL values.** Caller values travel as escaped string literals or validated identifiers, not
  as query parameters; the test checks the same safety: every caller value sits inside a literal
  that closes where it should and decodes back to the value, and none reaches the query as code.
  It found that the `REGEX` filter's raw literal could be closed early by a backslash before a
  quote, putting the rest of the value into the query; regex patterns now travel in a regular
  literal (`regex_literal`), and line breaks in any literal are escaped. The builders are pure
  string functions, so these tests need no `bigquery` extra.
- **Behavioral and planner wording of §3.** `run_welch_inference`'s lift is relative, so a KPI
  times c keeps the lift and scales the arms' means. The continuous planners take a relative
  MDE: mean and standard deviation times c at the same relative MDE give the same n.
- **Forecasting.** The point forecast is deterministic and does not depend on row order. The
  fitter stops at its own tolerance, so a scale factor that is not a power of two moves the point
  forecast by up to about 1% on a short, flat history; the scale tests use powers of two, which
  leave every value it fits on unchanged. The intervals come from unseeded random state and
  differ from call to call by up to 14% of a bound: more than a small fix, so new roadmap item
  C1.18, with a strict expected failure in the tests. C1.14 folded C1.18 in: the intervals are
  seeded, and the expected failure is now a passing test.
- **Regression tests** at the offsets of §4.1 and for the score limits:
  `tests/test_stats_proportions_oneway.py`, `tests/test_lin_score.py`,
  `tests/test_score_intervals.py`, `tests/test_bayesian.py`.
- **Calibration rerun** after the score and stream changes: fixed horizon, Lin and continuous
  (1,640 passed, the expected-failure cells unchanged in kind, about 4 minutes); Bayesian rules,
  Bayesian reliability, recommendation, methods disagree and Boschloo (1,429 passed, about 9
  minutes). R notebook 13 (score intervals against base R) still passes 732 of 732.

## 1. Goal

The calibration suite (C1.3) checks that each method keeps its error rates on a grid of designs.
It does not check that a method gives the same answer to the same question asked another way.
C1.4 adds tests of properties that hold whatever the data:

- **Invariance.** Renaming arms, reordering challengers, shuffling rows or looks, rescaling a
  continuous metric, and shifting a covariate leave the conclusion unchanged.
- **Symmetry.** Swapping control and challenger, or counting non-conversions instead of
  conversions, mirrors the difference and keeps a two-sided p-value.
- **Degenerate and extreme inputs.** 0% and 100% rates, n = 1 and 2, constant data, and values
  around 10¹² give a defined result with the right flags or a clear `ValueError`, never a crash,
  a NaN where a number is promised, or a p-value outside [0, 1].

C1.4 computes no new statistic. Where a property fails, the cause is numerical or a matter of
determinism, not of the method (§4). The fixes are small: centring before sums of squares
(decision 4), a clear error on overflow (decision 5), and Monte Carlo draws that do not depend
on the order of the arms (decision 3, §5). Every engine is covered (decision 2).

## 2. Today

Each engine has example-based tests, and `tests/test_frequentist_edge_cases.py` covers some
degenerate counts. No test checks a property over many generated inputs, and nothing covers
values far from the scale of the examples.

## 3. Properties

| Engine | Property | Equality |
|---|---|---|
| `analyze` (fixed, exact, bayesian) | renaming arms (control kept): same comparisons, same `input_hash` | exact |
| | reordering challengers: the same comparison per challenger | exact (bayesian after §5) |
| | two arms, control and challenger swapped: difference and interval mirrored, two-sided p equal, same significance | relative 1e-9 |
| | conversions replaced by non-conversions: the same mirror | relative 1e-9 |
| | more challenger conversions, the rest fixed: one-sided "greater" p does not increase | monotone |
| `analyze` (sequential, group_sequential) | looks given in any order: same trajectories | exact |
| | reordering challengers: same trajectory per challenger | exact |
| | group-sequential, two arms swapped: z mirrored at every look | relative 1e-9 |
| `SRMEngine.calculate_chi_squared` | permuting arms with their weights; scaling the weights | exact |
| `ContinuousMetricEngine` | values times c > 0 (10⁻⁶ to 10⁶): same route, same p | relative 1e-6 |
| | normal data plus a constant: same route, same p | relative 1e-6, see §4.1 |
| | arms renamed, rows shuffled: same p | relative 1e-9 (lognormal route after §5) |
| `run_lin_adjustment` | covariate x → a·x + b (a ≠ 0): same lift and p | relative 1e-6 |
| | continuous outcome times c: lift times c, same p; outcome plus a constant: same lift and p | relative 1e-6, see §4.1 |
| | rows shuffled: same result | relative 1e-9 |
| `BayesianEngine` (projections) | `simulate_uplift_distributions`, `run_monetary_projection`: reordering challengers gives the same distribution per challenger; a value per conversion times c scales the projection by c | exact after §5; relative 1e-9 |
| `InteractionEngine` | rows shuffled; test columns given in another order; levels renamed with the same alphabetical order: same terms and p | relative 1e-9 |
| | row-level data and the same data summed per combination (`prepare_aggregated_format`): same result | relative 1e-9 |
| | `screen_pairwise_interactions`: each pair's result does not depend on the other tests' columns being reordered | relative 1e-9 |
| `BehavioralEngine` | `run_welch_inference`: KPI times c, rows shuffled, the challenger renamed: same p, lift scaled by c | relative 1e-9 |
| `SRMEngine.diagnose_segments` | segments renamed or rows shuffled: the same rows per segment | exact |
| pre-test planners (`foe.pretest`) | sample size: does not fall as the MDE falls, as power rises or as alpha falls; power: does not fall as n rises; the power at the planned n reaches the target; the MDE table and the sample size invert each other | monotone; relative 1e-6 |
| | continuous planners: mean and standard deviation times c, absolute MDE times c: same n | relative 1e-9 |
| `foe.frequentist` power and risk | `calculate_analytical_power` monotone in n and in the effect; the bootstrap power within Monte Carlo error of it; `false_positive_risk` and `false_negative_discovery_rate` in [0, 1] and monotone in alpha, power and the prior | monotone; Monte Carlo error |
| `ForecastingEngine`, `TrafficForecastingEngine` | the series times c: forecast and interval times c; rows in another order: the same forecast | relative 1e-6 (§7) |
| `VizEngine` | every chart's values equal the result fields they are drawn from; degenerate results (§6) give data without NaN where a value is shown | exact |
| `foe.data` SQL builders | the same parameters give the same SQL; caller values travel as query parameters or validated identifiers, never pasted into the text | exact |
| every engine | degenerate and extreme inputs (§6): defined result or `ValueError`; p in [0, 1]; no NaN in a number field; intervals ordered | — |

The input hash depends on the arms' sorted label order (stability page), so it is checked only
where renaming keeps that order.

The prototype (§4) covered the engines of `analyze()`, the SRM check, the continuous engine and
Lin's adjustment. The other rows are new with decision 2; what they find is recorded when they
are implemented, and a failure that needs more than a small fix becomes a roadmap item.

## 4. What the prototype found

A prototype ran each property on seeded random inputs: conversion experiments with 2–4 arms,
20 to 50,000 visitors and rates from 1% to 97% (150 draws), continuous data from four families
(normal, lognormal, Gamma, per-visitor with 90% zeros) on both routes, and Lin's adjustment on
binary and continuous outcomes (20 draws). The one-sided p-value never rose with the
challenger's conversions (241 steps: the fixed test at 200, 2,000 and 50,000 visitors an arm,
the exact test at 20). Everything in §3 holds except the following.

### 4.1 Precision at large offsets

Shifting the data by a constant should change nothing. Relative error in the p-value, normal
data with standard deviation 10, 2,000 rows an arm:

| Offset | ANOVA route | Lin, outcome shifted | Lin, covariate shifted |
|---|---|---|---|
| 10⁶ | 1.6e-9 | 9.5e-7 | 6.0e-11 |
| 10⁹ | 1.5e-6 | 9.6e-4 | 6.8e-8 |
| 10¹² | 1.5e-3 | **1.5** (p 0.0002 → 0.0005) | 1.6e-4 |
| 10¹⁴ | 3.7e-2 | — | — |

A value of 10¹² is stored to about 10⁻⁴, so with a spread of 10 every method loses some
digits; that floor is 1.9e-5 at 10¹² (measured with an independent one-way ANOVA). FOE's ANOVA
(`foe/stats/oneway.py`) subtracts each group's mean from the data but takes the group means and
the grand mean of the uncentred values, so their difference keeps the rounding of 10¹². Taking
the grand mean out first brings it to the floor:

| Offset | FOE's ANOVA today | Grand mean subtracted first |
|---|---|---|
| 10⁹ | 1.5e-6 | 1.1e-8 |
| 10¹² | 1.5e-3 | 1.9e-5 |
| 10¹⁴ | 3.7e-2 | 1.9e-3 |

Lin's adjustment regresses the outcome uncentred, and at an offset of 10¹² its lift moves in the
second digit. Centring the outcome there, and the KPI on the other continuous routes, changes no
formula (decision 4); Lin's error after centring is measured when it is implemented.

### 4.2 Overflow

Continuous values around 10²⁰⁰ overflow the sums of squares; the engine then fails inside the
result model (`p_value` above 1) instead of raising a `ValueError`. Decision 5.

### 4.3 Monte Carlo results depend on arm order

The Bayesian engine and the lognormal route of the continuous engine draw from one seeded
generator, arm after arm. Reordering the challengers, or renaming arms so that their sorted
order changes, hands the draws to other arms: under the same seed, `prob_beat_control` moved by
up to 0.0004 (3 challengers, 100,000 draws) and the lognormal p-value by 0.0005, both within
their Monte Carlo error. The results stay reproducible for the same call; they are not identical
across equivalent calls. §5 makes them identical (decision 3).

### 4.4 Degenerate and extreme inputs that hold

- **Conversions:** 0% or 100% in one or both arms, n = 1 and 2, 10¹² and 10¹⁵ visitors, 2
  against 10¹² visitors: every method returns p in [0, 1] (or P(beat control) in [0, 1]), ordered
  intervals inside [−1, 1], no NaN, with `insufficient_variance`, `sparse_conversions` and
  `srm_detected` where they apply. The exact test returns p = 0 for 0 of 1,000 against 1,000 of
  1,000 (the true value underflows); the texts already never print p = 0.0000 (C1.7).
- **Continuous:** constant data give p = 1 with `primary_test_failed`; per-transaction data
  without two positive rows an arm raise a `ValueError` that names the arm.
- **Scale:** multiplying continuous values by 10⁻¹² to 10¹² keeps the route and the p-value to
  every printed digit.

## 5. Draws that do not depend on arm order

Each arm gets its own random stream, seeded from the call's seed and a key from that arm's own
data, so an arm draws the same values wherever it stands and whatever it is called:

- **Bayesian engine** (`_sample_posteriors`, used by `run_probability_analysis`,
  `simulate_uplift_distributions` and `run_monetary_projection`): the arm's stream is
  `numpy.random.SeedSequence([seed, visitors, conversions, k])`, where k counts the earlier arms
  with the same visitors and conversions (0 for the first). The arm's prior follows from its
  visitors (C1.15), so the key fixes the posterior.
- **Lognormal route** (`foe/continuous/lognormal.py`, fixed seed): the key is the SHA-256 of the
  arm's values as float64, sorted, as four 32-bit integers, then k as above.
- **Arms with identical data** get different streams (k), as two independent posteriors need
  them: identical draws would tie and bias `prob_being_best`. Reordering two such arms swaps
  their draws, so their results swap by Monte Carlo error; these are the only results that move
  with the order. The property tests use distinct arms for exact equality and test identical
  arms within Monte Carlo error.
- **What changes for callers.** The same seed and the same data still give the same result,
  call after call and on any engine. A seed now gives other draws than in 3.x, so seeded
  results move within their Monte Carlo error: a `changed` fragment says so, and the Bayesian
  calibration modules are rerun. Draws without a seed are unaffected in meaning.
- **Not changed:** the bootstrap power (`run_vectorized_bootstrap_power`) has a control and a
  challenger in fixed roles, and forecasting's mock data are examples, not results.

## 6. Degenerate and extreme inputs to test

| Input | Engines |
|---|---|
| 0% and 100% in one or both arms | fixed, exact, bayesian, sequential, group_sequential, Lin (binary) |
| n = 1 and 2 an arm | fixed, exact, bayesian, SRM |
| 10¹² and 10¹⁵ visitors; 2 against 10¹² | fixed, bayesian, sequential, group_sequential, SRM |
| constant values; a single value an arm; all zeros | continuous (both units), Lin |
| values and offsets 10⁻¹² to 10¹²; values around 10²⁰⁰ | continuous, Lin |
| one challenger at 0 conversions among several | fixed, bayesian |
| a combination of the factorial design without rows; a level at 0% or 100% | interaction (both methods) |
| baseline rates near 0 and 1; MDE near 0; power near 1; alpha near 0 | pre-test planners, power, risk |
| a flat series; a series of zeros; the shortest history accepted | forecasting |
| results with infinite interval bounds, NaN, empty trajectories | viz |
| labels with quotes, spaces and non-ASCII characters | SQL builders, every engine taking labels |

The exact test is checked only up to 40 visitors an arm, where it takes under a second.

## 7. Tooling

The ground rules allow `hypothesis` in tests. It generates inputs from strategies and, on a
failure, shrinks them to the smallest input that still fails, which is what makes a property
failure readable. It would join the `dev` extra (decision 1), with a CI profile that is
derandomized (the same examples every run) and a local profile that explores.

Runtime (decision 6): the property tests run in the default suite, within about 30 seconds in
total. The Bayesian engine at its default 100,000 draws is the slow part; property tests use
10,000 draws with a seed. A forecasting fit takes seconds, so its properties use one or two
examples each on the shortest history the forecasting tests use; if that alone breaks the
budget, those tests move to their own CI job, settled when implemented. The SQL builders need
the `bigquery` extra and are skipped without it, as the data tests are.

## 8. Code, tests, versions

- `tests/properties/` with one module per engine family (conversions, sequential, continuous,
  Lin, SRM, Bayesian projections, interaction, behavioral, pre-test, power and risk,
  forecasting, viz, SQL) and `strategies.py` (counts, arms, continuous samples, series).
- `hypothesis` in the `dev` extra; profiles in `tests/conftest.py`.
- Fixes from decisions 4 and 5 in `foe/stats/oneway.py`, `foe/frequentist/adjustment.py` and
  the continuous routes, each with a regression test at the offsets of §4.1.
- Per-arm streams (§5) in `foe/bayesian/engine.py` and `foe/continuous/lognormal.py`.
- Release: fragments `large-offsets.fixed.md` for the precision fixes and the overflow error
  (the numbers change only where the old ones were wrong in the fourth digit or worse) and
  `order-free-draws.changed.md` for the per-arm streams. The tests themselves need none.

## 9. Decisions

Each decision states what was chosen and why; the alternative follows.

1. **`hypothesis` in the `dev` extra**, derandomized in CI: shrinking turns a failure into the
   smallest failing input, and the ground rules allow it. Alternative: seeded NumPy generators
   in plain pytest parametrization, with no new test dependency and no shrinking.
2. **Every engine now** (§3): every public engine has properties and degenerate inputs, so no
   part of FOE is left to example tests alone. Alternative: the engines of `analyze()`, the SRM
   check, the continuous engine and Lin's adjustment first, the rest later.
3. **Draws that do not depend on arm order, in C1.4** (§5): equivalent calls give identical
   results, so the property tests can demand exact equality and a caller who reorders arms sees
   no change. Seeded results move once, within their Monte Carlo error. Alternative: test
   Monte Carlo results within four standard errors and leave the draws as they are.
4. **Fix the precision at large offsets in C1.4** by centring the outcome in Lin's
   adjustment and the KPI in the continuous routes before any sum of squares: no formula
   changes, and the tests of §3 can then hold to relative 1e-6 at offsets up to 10⁹ and 1e-4 at
   10¹² (the floor set by storing the inputs, §4.1). Alternative: document the limit and test
   only up to 10⁶.
5. **Values that overflow raise a `ValueError`** that says so, checked before the routes run
   (non-finite sums of squares). Alternative: leave the failure inside the result model.
6. **Property tests run in the default suite, within about 30 seconds**, with the exact test
   kept to 40 visitors an arm and the Bayesian engine to 10,000 draws. Alternative: a marker
   that CI runs as its own job, like the calibration modules, with more examples.
7. **Tolerances as in §3**: exact where the same arithmetic runs in another order of arms or
   rows, relative 1e-9 for mirrored computations, 1e-6 for rescaling and shifting (bounded by
   rounding in the inputs), Monte Carlo error for draws. Alternative: one loose tolerance (1e-6)
   everywhere.
