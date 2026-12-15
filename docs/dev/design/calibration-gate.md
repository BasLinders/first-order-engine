# Calibration gate (roadmap item C1.3), first engine: mSPRT

Status: **suite, mSPRT and group-sequential cells implemented 2026-12-13**, and the defect of §5.3
fixed by C1.9; **fixed-horizon z-test and Boschloo cells implemented 2026-12-14**, with the
defects of §6.4 and §7.4 (roadmap C1.10; §6.4 fixed 2026-12-15, §6.5); **continuous-metric cells implemented 2026-12-15**, with
the defects of §8.4 (roadmap C1.11; fixed as far as a test of means can be 2026-12-15, §8.5);
decisions in §13. The other engines follow, one PR each (§9).

C1.3 makes calibration a build gate. For every estimator, the suite measures a Monte Carlo
false-positive rate on a fixed grid, and coverage too where the method reports an interval. The
build fails when a measurement is outside tolerance. This note defines the suite once (§3) and
fills it engine by engine: the mixture sequential test (mSPRT, §4), the group-sequential test
(§5), the fixed-horizon z-test with its intervals (§6), Boschloo's exact test (§7) and the
continuous-metric engine (§8).

## 1. Goal

A user who reads a FOE status or interval should be able to look up, for that method, how often it
is wrong when nothing is going on and how often its interval misses. Before C1.3 that answer
existed for two methods, in two test files, in two formats. After C1.3 it exists for every method,
in one suite and one format, and the A10 validation page is generated from it.

## 2. Before C1.3

Two engines already had Monte Carlo checks, each written for its own item:

| File | Method | What it checks | Replicates |
|---|---|---|---|
| `tests/test_calibration_relative_lift.py` | Fieller, MOVER (C1.5) | Coverage of the relative lift, two-sided, 4 MC SE | 20,000 per cell |
| `tests/test_gsd_boundaries.py` | Group-sequential (C1.8) | False-positive rate, Brownian and binomial, 4 MC SE | 200,000 / 20,000 |

The mSPRT engine (`foe/sequential/engine.py`) had no calibration check. Its tests
(`tests/test_sequential.py`) checked only direction, shapes and input errors.

## 3. The suite

### 3.1 Layout

- `tests/calibration/` has one module per engine (`test_msprt.py` first), plus `_cells.py` with the
  shared pieces: the cell id, the seed, the Monte Carlo standard error, the pass rule (§3.3) and
  the report row. A module's file name must differ from every file name in `tests/`:
  pytest imports test files by base name, so `tests/calibration/test_frequentist.py` and
  `tests/test_frequentist.py` cannot both exist (hence `test_fixed_horizon.py`,
  `test_boschloo_exact.py`, `test_continuous_metrics.py`).
- Every test carries the pytest marker `calibration`, registered in `pyproject.toml`.
  `pytest -m calibration` runs the suite alone, and `-m "not calibration"` skips it.
- The two existing calibration files moved into the suite with their engine's slice: C1.8's
  checks with the group-sequential cells (§5), C1.5's with the fixed-horizon cells (§6).

### 3.2 Claims

Each cell tests one claim the method makes. A claim has a kind:

- **At most** (one-sided). The method promises to keep an error rate at or below a nominal value:
  a false-positive rate at or below α, or a futility error at or below β. The cell fails if the
  estimate is too high. A conservative result passes and is reported.
- **Exactly** (two-sided). The method claims nominal coverage, such as the group-sequential
  boundaries on normal data (§5.1) or C1.5's relative-lift interval at moderate counts (§6.2). The
  cell fails if the estimate is too high or too low. On whole-number counts a method is usually
  conservative at small counts, so binomial cells are "at most" (§5.1, §6.2).
- **Reference**: a row that is measured and reported but not gated. A10 uses these rows for
  comparisons, such as a fixed-horizon test checked at every look.

The method's own documentation decides the kind. The mSPRT claims only "at most".

A cell that fails because of a defect already on the roadmap is marked as an expected failure
(`xfail`) with the item's ID, and the tolerance stays as it is. The row still goes into the
report, with `passed: false` when it fails. Two kinds of mark:

- **Strict**, for a cell more than 5 MC standard errors over the tolerance. When the fix makes
  the cell pass, the mark turns the test red until the cell is taken off the list.
- **Not strict**, for a cell of the defect within 5 MC standard errors of the tolerance, on
  either side. Such a cell can pass or fail on other draws (§3.4), so a strict mark would fail
  the build by chance.

With `FOE_CALIBRATION_SEED` set, no mark is strict. The fix removes both lists.

### 3.3 Tolerance

A cell fails when its estimate is more than **4 Monte Carlo standard errors** past the nominal
value on the failing side. The standard error is computed at the nominal value, √(p(1 − p)/R).
The C1.5 and C1.8 tests already use this rule. At 20,000 replicates and a nominal 5%, the
threshold is 5.62%. If the true rate is exactly nominal, a single cell fails with probability
about 3·10⁻⁵. A grid of 200 such cells then has about a 0.6% chance of one spurious failure per
new seed. Seeds are fixed (§3.4), so with a given NumPy version a grid that passes keeps
passing. Cells whose true rate sits near the tolerance are the exception: on another NumPy
version they are fresh draws and may land on either side. Healthy cells sit at or below nominal,
4 MC standard errors from the tolerance, so this only matters for cells of a known defect.

This tolerance concerns the simulation's own sampling error. It says how far a simulated error
rate may sit from its nominal value before the gap counts as real. It is unrelated to capping
outliers at k standard deviations of a metric, which changes the data being analysed (§8, item 5).

### 3.4 Seeds

Each cell's seed is a hash of its cell id (engine, claim and grid values). Adding a cell therefore
changes no other cell's draws, and a run is reproducible with the same NumPy version. NumPy does
not keep its random streams identical across versions: in one group-sequential cell, NumPy 2.3.5
and 2.5.5 give 5.695% and 5.605% from the same seed and the same boundaries. The environment
variable
`FOE_CALIBRATION_SEED` offsets every seed, so the suite can be rerun on fresh draws to check that a
pass does not depend on the seed.

### 3.5 Report

Every cell yields one row: cell id, engine, claim, kind, nominal value, estimate, MC standard
error, replicates, seed, pass (null for reference rows), method (`monte_carlo` or `exact`) and
slack (§6.2; 0 elsewhere). An exact row has 0 replicates and seed 0, and its MC standard error is
the one its band is computed from. With
`pytest -m calibration --calibration-report=PATH`, the suite writes the rows to `PATH` as JSON. A
normal test run writes nothing. In CI the file can be kept as a job artifact. A10 turns it into
`docs/validation.md`, a page committed at release time. The suite stores no results anywhere else
and needs no database: it runs when the tests run, on every pull request and push, and never in a
caller's environment.

### 3.6 Cost

The cells are vectorised over replicates. On the maintainer's laptop the 252 mSPRT cells run in
51 s, the 445 group-sequential cells in 91 s and the 870 fixed-horizon tests (880 report rows)
in 13 s, the 784 Boschloo tests in 67 s (both exact, §6.1, §7.1) and the 422 continuous-metric
tests in about 2 minutes (§8.1), inside the normal test run. After C1.11 the continuous module has
700 tests; it computes its designs in parallel processes (`FOE_CALIBRATION_WORKERS`, default up
to 8; the results do not depend on it, as every design has its own seed) and takes about 2
minutes with 8 processes, about 5½ in one (§8.5).

## 4. mSPRT

### 4.1 What the engine computes

For each challenger and date, the engine works from cumulative counts. It takes:

- the observed difference Δ̂: challenger rate minus control rate, or minus `baseline_cr` in a
  one-sample test;
- its variance V, from the pooled rate (or from `baseline_cr`);
- the log of the mixture likelihood ratio,

  log Λ = ½ [ log(V / (V + τ)) + Δ̂² τ / (V (V + τ)) ],

  with mixing variance τ (`tau`, by convention MDE²).

The formula follows from the mixture likelihood ratio of Johari, Pekelis & Walsh, eq. (7): the
likelihood of Δ̂ integrated over the mixing distribution, divided by its likelihood under the null.
With Δ̂ ~ N(θ, V) and θ ~ N(0, τ), the numerator is the N(0, V + τ) density at Δ̂ and the
denominator is the N(0, V) density, so

  Λ = √(V / (V + τ)) · exp(Δ̂² τ / (2V(V + τ))).

The paper's normal example uses unit variance and gives no closed form with V, so this step is
derived here.

The status at each look:

- `winner`: log Λ ≥ log(K/α) and Δ̂ > 0, where K is the number of challengers (Bonferroni);
- `significant_loss`: the same boundary is crossed with Δ̂ ≤ 0;
- `loser`: log Λ ≤ log β;
- otherwise `continue`, or `cap_reached` once the visitor cap is hit.

### 4.2 Claims

1. **False positives: at most α.** The test rejects when Λ ≥ 1/α (eq. (8)). Section 5.2 of the
   paper says this threshold "ensures Type I error is controlled at level α, via standard martingale
   techniques", at any stopping time. That holds exactly for normal data with known variance. For
   binary data FOE plugs in an estimated variance, and the paper calls the resulting control
   approximate (Section 6.1, read in summary; to be confirmed against the full text). The guarantee
   is therefore not exact for FOE's use, and the simulation is the evidence. The cell measures how
   often any look crosses the upper boundary under the null. With K challengers it counts a
   crossing by any of them (family-wise).
2. **Futility error at the MDE: at most β.** The paper defines no lower boundary. The futility
   boundary log β is FOE's own addition, and no source gives it an error rate. The cell measures
   how often the first boundary a trajectory crosses is the futility boundary when the true
   difference equals the MDE (√τ). It is gated against β.

Coverage does not apply yet, because the mSPRT reports no interval. Confidence sequences come with
A6.

### 4.3 Audit

The audit used the engine's own `calculate_llr_vectorized` and `calculate_boundaries`. Setup:

- two arms of equal size, with binomial daily counts;
- a look every day;
- α = 0.05, β = 0.2, one challenger;
- 20,000 replicates for the null rows (MC SE 0.15 percentage points at 5%) and 10,000 for the rows
  below the MDE.

**Null, two-sample.** "Upper crossed" is the share of trajectories that ever cross the upper
boundary. "`winner` first" is the share whose first boundary crossing is a `winner`.

| Base rate | Visitors per arm per day | Days | τ (MDE) | Upper crossed | `winner` first |
|---|---|---|---|---|---|
| 5% | 1,000 | 28 | 0.0004 (2 pp) | 1.54% | 0.76% |
| 5% | 1,000 | 28 | 0.0001 (1 pp) | 1.63% | 0.84% |
| 2% | 500 | 28 | 0.0004 (2 pp) | 1.33% | 0.65% |
| 5% | 200 | 56 | 0.0004 (2 pp) | 1.86% | 0.90% |
| 1% | 5,000 | 28 | 0.00004 (0.63 pp) | 1.20% | 0.52% |
| 5% | 1,000 | 28 | 0.01 (10 pp, `SequentialConfig` default) | 0.43% | 0.09% |
| 10% | 100 | 28 | 0.0004 (2 pp) | 1.06% | 0.51% |
| 1% | 10 | 60 | 0.0004 (2 pp) | 0.24% | 0.09% |

**Null, one-sample:**

- 1.37% (5% base rate, 1,000 a day, 28 days);
- 1.97% (2%, 100 a day);
- 2.59% (1%, 20 a day, 56 days, τ = 0.0001).

The false-positive rate is below α in every cell, by a factor of about 2 to 20. Daily looks and the
plug-in variance make the test conservative, not anti-conservative. There is nothing to fix here:
the conservatism is the price of the always-valid guarantee, and it is reported, not gated.

**Futility.** The share of trajectories whose first boundary crossing is `loser`, by the true
difference as a fraction of the MDE:

| Base rate | Visitors per arm per day | Days | MDE | δ = ¼ MDE | ½ MDE | ¾ MDE | MDE |
|---|---|---|---|---|---|---|---|
| 5% | 1,000 | 28 | 1 pp | 18.8% | 1.9% | 0.03% | 0.0% |
| 5% | 200 | 56 | 2 pp | 33.6% | 2.7% | 0.03% | 0.0% |
| 5% | 50 | 28 | 2 pp | 0.0% | 0.0% | 0.0% | 0.0% |

At the MDE the futility error is 0, well within β. Below the MDE it is not small. With a true gain
of a quarter of the MDE, between one trajectory in five and one in three stops at `loser`. The
conclusion text said such a variant was "highly unlikely to result in a positive impact". The
boundary supports less than that: the data favour "no difference" over the mixture by a factor
1/β, which does not rule out a smaller positive effect. The text claimed more than the numbers
support (ground rule "prose follows the numbers"), so it now says what the boundary means
(decision 5).

### 4.4 Grid and results

| Dimension | Values |
|---|---|
| Base rate | 1%, 5%, 20% |
| Control visitors per day | 20, 200, 2,000 |
| Days (one look a day) | 14, 56 |
| MDE (τ = MDE²) | 10% and 30% of the base rate |
| Split (challenger : control visitors) | 1 : 1, 1 : 4 |
| Challengers | 1, 3 (family-wise, Bonferroni) |

The cells:

| Cells | Claim | Kind | Count | Result |
|---|---|---|---|---|
| Two-sample, full grid | False-positive rate ≤ α | At most | 144 | 0.0% to 2.25%; all pass |
| One-sample (base rate, visitors, days, MDE) | False-positive rate ≤ α | At most | 36 | Included in the range above; all pass |
| Two-sample, 1 : 1, one challenger | Futility at the MDE ≤ β | At most | 36 | 0.0% in every cell |
| The same | Futility at ¼ MDE | Reference | 36 | Up to 40% |
| Two-sample, one challenger | Fixed-horizon z-test checked every day | Reference | 72 | 9% to 34% |

A further test checks that `process_test_trajectory` gives the same statistic and statuses as the
vectorised path on simulated data, so the gate measures what callers get.

## 5. Group-sequential

### 5.1 Claims

The engine (`GSDEngine`, C1.8) spends α by Lan–DeMets error spending, with boundaries from the
recursion of the [derivation note](../derivations/group-sequential-boundaries.md).

1. **Normal data: exactly α.** For a statistic that is normal with independent increments, the
   boundaries spend exactly α by the final look. The cells simulate Brownian motion at 4, 10 and
   28 equally spaced looks, for both spending functions, one- and two-sided, at 200,000
   replicates, and gate the rate two-sided. These cells check the recursion itself.
2. **Binomial counts: at most α.** With conversion counts the statistic (since C1.9 the
   skewness-corrected score, before it the pooled z) is only approximately normal. The cells measure how often any look
   crosses its boundary under the null, family-wise over K challengers (Šidák). Whole-number
   counts make small-count cells conservative (in an audit of the same grid, 133 of 432 cells
   were below the lower 4-SE band), so these cells are "at most", not "exactly".

### 5.2 Grid and results

| Dimension | Values |
|---|---|
| Base rate | 1%, 5%, 20% |
| Control visitors per day | 20, 200, 2,000 |
| Days (one look a day) | 14, 56 |
| Spending function | O'Brien–Fleming-type, Pocock-type |
| Alternative | two-sided, greater, less |
| Split (challenger : control visitors) | 1 : 1, 1 : 4 |
| Challengers | 1, 3 (family-wise, Šidák) |

`max_visitors` is the visitors of the control and one challenger by the last day, so the last
look is the final look. Each design's boundaries come from one call of `process_test_trajectory`;
they depend only on the visitor counts. A further test checks the statuses of simulated
trajectories against the engine.

| Cells | Count | Result |
|---|---|---|
| Normal data | 12 | Pass |
| Binomial, 1 : 1 split | 216 | All pass |
| Binomial, 1 : 4 split | 216 | With the pooled z: 175 pass and 41 fail (§5.3). With the corrected score (C1.9): all pass |
| One-sample (added with C1.9) | 108 | All pass but six cells with 20 visitors a day and "less", non-strict expected failures (two of them above the tolerance). Exact rates show why: with one arm the rate swings around α as the sample size changes, right on average but up to 6.6% at a single size when 10–40 conversions are expected ([C1.9 note](../derivations/two-proportion-skewness.md) §4–5). A 4-SE cell at 20,000 replicates cannot see swings of half a point |

### 5.3 Defect: the pooled z with unequal arms

All 41 failing cells have the 1 : 4 split. Thirty-seven are one-sided "greater", up to 12.4% at a
nominal 5% (Pocock-type, three challengers, 5% base rate, 20 control visitors a day, 14 days) and
9.2% with one challenger. The other four are two-sided with small counts (5.8% to 6.0%). The
mirror direction, "less", is too conservative, down to 0%.

The boundaries are not the cause. Boundaries computed in base R by nested quadrature (the method of
notebook 09) equal FOE's to four decimals for the designs checked. The cause is the statistic.
With unequal arms the pooled z is skewed in its far tail, where the boundaries are: the smaller
arm's rate has a heavy right tail at low counts. Error spending makes it worse, because it tests
at the early looks, where counts are smallest. The fixed-horizon z-test has the same defect with
a single look when it uses the pooled z. Exact null probabilities in base R, by summing binomial probabilities over every
outcome, at a 1 : 4 split (1,400 and 5,600 visitors, 1% base rate) give:

| Nominal | "greater" | "less" |
|---|---|---|
| 1.67% | 2.005% | 1.19% |
| 5% | 5.55% | 4.48% |

At an even split, the same calculation gives 1.683% on both sides at a nominal 1.70%.

Three changes were tried, and none removes the defect:

- Waiting for enough expected conversions in the smaller arm before the first look. At 20
  expected conversions an 8.3% cell still gives 5.9%.
- The unpooled z, which moves the excess to "less" (7.6% at 5%).
- An arcsine transform, which also leans to one side (2.39% for "less" at 1.67%).

The fix is a different test statistic, the skewness-corrected score of roadmap item C1.9
([derivation note](../derivations/two-proportion-skewness.md)). With it, all 432 two-sample cells
pass and the expected-failure lists are gone. One-sample tests are right on average but swing
around α at small counts (C1.9 note, §4).

## 6. Fixed-horizon z-test and relative lift

### 6.1 What the engine computes, and how the cells compute it

`run_synthesis` (`foe/frequentist/engine.py`) compares each challenger with the control by a Wald
z-test on the difference of rates, with the unpooled standard error
SE = √(p̂₁(1 − p̂₁)/n₁ + p̂₀(1 − p̂₀)/n₀), scaled by √φ when a reduction factor is set; α is Šidák-
adjusted over the challengers. `ci_diff` is the Wald interval d ± z·SE, and `ci_relative` is
Fieller's interval for p₁/p₀ − 1 with the same arm variances (C1.5), so it excludes 0 exactly when
the test rejects. When both arms are at 0% or 100% (SE = 0) the engine falls back to the pooled SE,
Newcombe's interval and MOVER.

A fixed-horizon test on two binomial counts needs no simulation. The cells enumerate every pair of
counts with its probability (binomial mass below 10⁻¹³ per arm is dropped) and compute the exact
rate. They reproduce the engine's arithmetic on arrays; for every design the reproduction is
checked against `run_synthesis` at 13 sampled outcomes, including the most likely one, and the
fallback outcomes are taken from the engine itself. Given the control count the challengers are
independent, so the family-wise rate over K challengers is exact too:
Σ P(x₀)·(1 − (1 − r(x₀))ᴷ), with r(x₀) one challenger's rejection probability given the control
count x₀.

An exact rate has no sampling error. The cells hold it to the band a 20,000-replicate cell would
get (5.62% at a nominal 5%, 2.72% at 2.5%), so verdicts compare with the other engines' cells.
Exact rates do not depend on the NumPy version, so every expected failure is strict (§3.2).

### 6.2 Claims

1. **False-positive rate: at most α**, family-wise over K challengers.
2. **Intervals: each finite tail misses at most its share**: α/2 per tail for two-sided
   intervals, α for the one bound of a one-sided interval, at a true relative lift of 10% and 30%
   (the null is claim 1). For `ci_relative` an unbounded interval counts as covering; an undefined
   one (`None`: no conversions in the control, or none in the challenger) is left out, and how
   often it happens is a reference row.
3. **The C1.5 checks, unchanged**: two-sided coverage of the Fieller interval exactly 95%, each tail
   2.5% within the band plus 0.002 (the slack C1.5 set), at four points with equal arms; at about 10
   conversions an arm, misses at most 5% and 2.5% a tail, coverage at most 97.5%. The skewed-revenue
   point stays a simulation (4,000 replicates), as its data are continuous.

### 6.3 Grid and results

| Dimension | Values |
|---|---|
| Base rate | 1%, 5%, 20% |
| Control visitors | 200, 1,000, 5,000, 20,000 |
| Challenger : control | 1 : 4, 1 : 1, 4 : 1 |
| Alternative | two-sided, greater, less |
| Challengers (false positives) | 1, 3 |
| True lift (intervals) | 10%, 30% |

| Cells | Count | Result |
|---|---|---|
| False positives, 1 : 1 | 72 | 70 pass. Two fail at 1% and 200 visitors an arm, about 2 expected conversions each (5.85%, one-sided); nearly every outcome there carries `sparse_conversions` |
| False positives, 1 : 4 | 72 | 29 fail, up to 23.7% |
| False positives, 4 : 1 | 72 | 13 fail, up to 14.9% |
| Interval tails, 1 : 1 | 192 | 191 pass; one fails in the same sparse design |
| Interval tails, 1 : 4 and 4 : 1 | 384 | 107 fail (`ci_diff` up to 31%, `ci_relative` up to 8.1%, at a nominal 2.5% or 5%) |
| `ci_relative` undefined (reference) | 72 | Up to 63% at 1% with 200 control and 50 challenger visitors; below 10⁻⁶ from 5,000 control visitors on |
| C1.5 checks | 16 | All pass |

The failing cells were strict expected failures: `UNEQUAL_ARMS` and `UNEQUAL_ARMS_INTERVALS`
pointing to C1.10, and `SPARSE_EQUAL_ARMS` and `SPARSE_EQUAL_ARMS_INTERVALS` to the sparse counts.
These are the results with the Wald test; §6.5 gives them after the fix.

### 6.4 Defect: the unpooled z with unequal arms

With unequal arms the Wald statistic is skewed, the other way round from the group-sequential
pooled z (§5.3): the direction against the smaller arm rejects too often and the direction in its
favour too rarely. One challenger, a nominal 5%:

| Design | Expected conversions in the smaller arm | "Less" (challenger smaller) | Two-sided |
|---|---|---|---|
| 1%, 1,000 : 250 | 2.5 | 12.4% | 10.2% |
| 5%, 1,000 : 250 | 12.5 | 7.4% | 5.8% |
| 1%, 5,000 : 1,250 | 12.5 | 7.4% | 5.7% |
| 1%, 20,000 : 5,000 | 50 | 6.1% | 5.2% |

With three such challengers, 1% and 20,000 : 5,000, the family-wise "less" rate is 7.0%. A smaller
control (4 : 1) mirrors it in "greater". The `sparse_conversions` flag does not cover the defect:
at 12.5 and 50 expected conversions almost no outcome carries it. `ci_diff` and `ci_relative` miss
on the same side, as they invert the same statistic.

The C1.9 statistic (skewness-corrected score) at a fixed horizon, on the same 108 null cells with
one challenger: 2 over the band, both with 2.5 expected conversions in the smaller arm, against 26
for the Wald z. Laud (2017), the C1.9 source, also gives the intervals of that statistic for the
difference and the ratio (Appendix A.1, A.2). Roadmap item C1.10 replaces the statistic and both
intervals, after the other C1.3 slices; the cells here then come off their lists.

### 6.5 After the fix (C1.10)

`run_synthesis` now tests with the skewness-corrected score and reports the intervals that invert
it ([derivation note](../derivations/fixed-horizon-score.md)). The cells reproduce the score on
arrays: the p-value from the score at the null, and an interval's miss from the score at the true
value, since the score decreases in the parameter (the upper limit is below the truth exactly when
the score there is below −z). No root search is needed, and every design still checks the
reproduction against `run_synthesis`. The module takes about 40 s instead of 13 s.

866 cells pass. Four remain strict expected failures (`SPARSE`, `SPARSE_INTERVALS`), all with about
two expected conversions in the smaller arm, where nearly every outcome carries
`sparse_conversions`: "less" at 1%, 1,000 : 250 (5.70%) and at 5%, 200 : 50 (5.67%); the upper tail
of `ci_diff` at 1%, 200 : 200, lift 10%, "greater" (5.77%); and the lower tail at 1%, 1,000 : 250,
lift 10%, "less" (5.76%). Notebook 11 recomputes the rates with the score test in base R.

## 7. Boschloo's exact test

### 7.1 What the engine computes, and how the cells compute it

`BoschlooEngine.run` (`foe/frequentist/boschloo.py`) takes its p-value from scipy's
`boschloo_exact`: the supremum over the common conversion rate (the nuisance parameter) of the
probability of the tables whose Fisher one-sided p-value is at most the observed one. scipy finds
the supremum numerically (32 Sobol points, then a local search). α is Šidák-adjusted. `ci_diff` is
Newcombe's hybrid score interval and `ci_relative` MOVER with Wilson limits; neither is derived
from the test (the module docstring says so). By default the engine refuses more than 1,000
visitors in an arm.

The cells are exact, as in §6.1. The p-value rises with the table's Fisher statistic, so the
rejection region is the set of tables below a threshold of that statistic. The cells find the
threshold by bisection with the engine's p-value and check the region against the engine at 12
random tables; "less" is "greater" with the arms swapped, and the two-sided region (twice the
smaller one-sided p-value) is the union of the one-sided regions at α/2, checked against the
engine's two-sided p-value. The intervals are reproduced on arrays and checked against
`foe.frequentist.confidence` at 15 random tables per design.

The grid stops at 100 control visitors. With 200 : 800 visitors the engine calls alone took five
minutes; with the cap the module runs in 67 s.

### 7.2 Claims

1. **False-positive rate: at most α**, family-wise over K challengers, at the grid's base rates
   and at its largest over base rates 0.001 to 0.999: an exact test claims control at every rate.
2. **Intervals: each finite tail misses at most its share** (α/2 a tail two-sided, α one-sided),
   at a true lift of 0%, 10% and 30%. The null is included, as the intervals are not the test.
3. **Reference rows**: how often `ci_diff` and `is_significant` disagree under the null (the
   interval excludes 0 and the test does not reject, or the reverse), and how often `ci_relative`
   is undefined (no conversions in an arm).

### 7.3 Grid and results

| Dimension | Values |
|---|---|
| Base rate | 1%, 5%, 20% |
| Control visitors | 20, 50, 100 |
| Challenger : control | 1 : 4, 1 : 1, 4 : 1 |
| Alternative | two-sided, greater, less |
| Challengers (false positives) | 1, 3 |
| True lift (intervals) | 0%, 10%, 30% |

| Cells | Count | Result |
|---|---|---|
| False positives at the grid's base rates | 162 | All pass; highest 4.81% |
| False positives, largest over base rates | 54 | All pass; highest 4.99% |
| Interval tails, 1 : 1 | 216 | 214 pass; two `ci_relative` tails at a 20% base rate fail (3.6% at a nominal 2.5%, 6.0% at 5%) |
| Interval tails, 1 : 4 and 4 : 1 | 432 | 94 fail: `ci_diff` up to 4.1% a tail two-sided and 9.9% one-sided, `ci_relative` up to 4.2% and 6.9% |
| Test and `ci_diff` disagree (reference) | 81 | Up to 7.3% (5%, 20 : 5 visitors, "greater") |
| `ci_relative` undefined (reference) | 81 | Up to 99% (1%, 20 : 5 visitors) |

R notebook 11 recomputes the regions and rates of a subset of these cells in base R (§12).

### 7.4 Defect: interval tails at small counts

Newcombe's and MOVER's tails are unequal at small counts, most with unequal arms, and the excess
falls on the side that favours the smaller arm: with a small challenger the interval lies above
the truth too often, with a small control below it. The worst one-sided bound misses 9.9% at a
nominal 5% (5% base rate, 20 control and 5 challenger visitors, true lift 10%). The same intervals
are the fallback of `run_synthesis` when both arms are at 0% or 100% (§6.1). Laud (2017), the
source of C1.9, is about equal-tailed intervals and compares Newcombe's hybrid interval; roadmap
item C1.10 now covers these intervals as well. The failing tails are strict expected failures
(`SMALL_COUNTS_INTERVALS`).

## 8. Continuous metrics

### 8.1 What the engine computes, and how the cells compute it

`run_comparison_suite` (`foe/continuous/engine.py`) runs one global test of equal means over all
arms, at α = 0.05, on one of two routes:

- **Heuristic route.** A count gate first: non-negative whole numbers with few distinct values
  go to a negative-binomial (NB2) likelihood-ratio test with one dispersion for all arms.
  Otherwise the D'Agostino–Pearson test on the residuals and Levene's test (median centre) choose
  ANOVA (both pass) or Welch's ANOVA. On lognormal data the residuals fail the normality test
  in almost every replicate, so the route is Welch's ANOVA.
- **Gamma route.** A Wald test that the arms' log means are equal, in a Gamma GLM with log link
  and one Pearson dispersion φ for all arms. Per visitor, the mean is the two-part hurdle
  mean, conversion rate times mean spend per buyer, and the conversion part adds
  (1 − p)/(n p) to each log mean's variance.

Per transaction every row has a positive value; per visitor 5% of the visitors buy and the rest
are zeros. Alongside the global test the engine reports Games-Howell (after Welch) or
Tukey–Kramer (after ANOVA) all-pairs intervals, and `estimate_monetary_impact_per_variant`
projects the difference in mean per visitor with a z-interval. `winsorize_series` caps values
before the analysis, at the caller's choice; with `exclude_zeros` the caps come from the positive
values.

The cells simulate 20,000 replicates and reproduce each route on arrays: power sums per arm
give the means, variances and residual moments; medians are taken only where the normality test
passes, as Levene's test matters only there; per visitor only the buyers are drawn, and with
most values zero every arm's median is 0, so Levene's test is ANOVA on the values. The NB2
likelihood is maximised over the dispersion on count histograms (a log grid, then golden
section). `test_routes_match_the_engine` checks every route, the interval half-widths and both
caps against the engine and its helpers on simulated data sets (p-values to a relative 10⁻⁹).
The draws of a design are shared by the claims on them, seeded from the design.

### 8.2 Claims

1. **False-positive rate: at most α**, for the global test under equal means, on both routes,
   per transaction and per visitor, with 1 and 3 challengers; on negative-binomial counts, the
   NB2 test.
2. **All-pairs intervals: at most α missed** (any of the six pairs, three challengers): Games-
   Howell on the lognormal designs at equal means, Tukey–Kramer on normal data with equal
   variances, its own assumptions.
3. **Monetary interval: each tail misses at most α/2**, per visitor, at a true lift of 0% and 30%
   (the challenger's values scaled by 1.3).
4. **Winsorized data**, capped at the 1st and 99th percentiles or at the mean ± 3 SD of the pooled
   buyers of both arms: the false-positive rate at most α with identical arms, and the monetary
   interval's tails at most α/2 around the difference of the capped means. Capping changes the
   estimand: the analysis then estimates the mean of the capped metric, so the truth is the
   difference of the arms' means capped at the caps the pooled caps estimate (those of the mixture
   of both arms' buyers).

### 8.3 Grid and results

| Dimension | Values |
|---|---|
| Lognormal shape σ, control and challengers | (0.5, 0.5), (1, 1), (1.5, 1.5), (1.5, 0.75), (0.75, 1.5); mean 1 |
| Per transaction: control rows | 50, 200 |
| Per visitor: control visitors | 2,000, 10,000 (three challengers at 2,000 only) |
| Challenger : control | 1 : 4, 1 : 1, 4 : 1 |
| Challengers | 1, 3 |
| Negative binomial | mean 0.5 and 3; dispersion (control, challenger) (0.5, 0.5), (2, 2), (2, 0.5), (0.5, 2); 200 control rows; one challenger |
| Monetary interval | the per-visitor designs with one challenger; lift 0%, and 30% at 2,000 visitors |
| Winsorizing | σ (1, 1) and (1.5, 1.5); 2,000 control visitors; lift 0% and 30% |

| Cells | Count | Result |
|---|---|---|
| False positives, light tails (σ 0.5), both routes | 42 | 9 fail, up to 7.2%, all with an arm of 50 rows or fewer, or of 500 visitors (about 25 buyers) |
| False positives, heuristic route (Welch), heavier tails | 84 | 68 fail, up to 40.7% (three challengers of 12 rows); per visitor up to 29.4% |
| False positives, Gamma route, equal heavier tails | 42 | 33 fail, up to 15.9% |
| False positives, Gamma route, unequal tails | 42 | 28 fail, up to 47.5%; 0.5% when the larger arm has the heavier tail |
| False positives, negative binomial, equal dispersion | 12 | All pass, at most 5.44% |
| False positives, negative binomial, unequal dispersion | 12 | 7 fail, up to 16.2%; 1.1% the other way |
| Games-Howell intervals | 30 | 16 fail, up to 42.0% |
| Tukey–Kramer intervals, normal data | 6 | All pass, at most 5.04% |
| Monetary interval tails | 90 | 35 fail, up to 19.0% at a nominal 2.5% |
| Winsorized false positives | 12 | 6 fail, up to 9.7% |
| Winsorized interval tails | 48 | 18 fail, up to 9.9% |

220 of the 420 cells fail: 177 are strict expected failures under C1.11 (`C1_11`), and 82 cells
clearly above nominal and within 5 MC standard errors of the tolerance are not strict
(`NEAR_TOLERANCE`, §3.2; 43 of them fail with these draws). R notebook 12 checks the routes on
data sets and six cells on R's own draws (§12).

### 8.4 Defects

Two defects, both in tests of means, at the sample sizes of the grid:

1. **One dispersion for all arms.** The Gamma route (per transaction), the hurdle (per visitor)
   and the NB2 test estimate one dispersion from all arms. When the arms' spreads differ (equal
   means, different coefficients of variation), the pooled dispersion misstates the variance of
   each arm's mean, as a pooled-variance t-test does: when the smaller arm has the heavier tail
   the test rejects far too often, otherwise far too rarely. Per visitor with 10,000 and 2,500
   visitors: 21.8% with the heavier tail (σ 1.5 against 0.75) in the 2,500-visitor challenger and
   21.2% with it in a 2,500-visitor control, against 1.3% and 0.7% with the heavier tail in the
   larger arm. The error does not shrink with the sample: an audit with
   the engine gave 22.3% with 40,000 and 10,000 visitors. The module docstring of
   `foe/continuous/gamma_means.py` says the Pearson dispersion stays consistent for the variance
   when the Gamma shape is wrong; that holds for one shape shared by all arms, not when the arms'
   shapes differ. Negative binomial counts: 16.2% with dispersion 2 in the 200-row control and
   0.5 in the 800-row challenger.
2. **Heavy tails.** A test of means on heavy-tailed data relies on the means being nearly normal.
   With σ = 1.5 (skewness about 33) a mean of hundreds of values is still skewed. With equal arms
   and shapes the skews cancel in the difference; with unequal arm sizes or shapes they do not,
   and Welch's ANOVA, Games-Howell and the monetary z-interval reject or miss too often: 9.2% at
   1,000 rows an arm with unequal shapes and about 9% at 2,000 and 500 rows (an engine audit at
   400 replicates), up to 40.7%
   with 12-row arms. The error shrinks as the sample grows. The engine's comment that Welch
   stays valid on non-normal data because group means are approximately normal is right only
   asymptotically. Winsorizing at the 1st and 99th percentiles or at 3 SD does not remove it at
   σ = 1.5 (9.7%). The Gamma route's Wald test on the log means with a normal reference also
   exceeds α with equal heavy tails at small samples (up to 15.9%).

Roadmap item C1.11 addresses both, starting with the per-visitor test: a dispersion per arm for the
Gamma route, the hurdle and the NB2 test, and a test of means that holds on heavy tails at these
sample sizes, from its own derivation note.

### 8.5 After the fix (C1.11)

The [derivation note](../derivations/continuous-means.md) gives each arm its own dispersion on the
Gamma route (Welch's test on the log-means), tests counts with Welch's ANOVA, and sends non-normal
data whose log values pass D'Agostino's test to a lognormal test of means (Krishnamoorthy and
Mathew's generalized variable). The cells reproduce the new routes on arrays: the per-arm log
power sums give the check and the generalized variable, with two arms by quadrature and with more
by Monte Carlo, each in two stages that are exact where the decision is close (note §9,
item 9). New cells: Lomax spend at both units, the lognormal interval's
tails, and per-visitor designs at 40,000 and 160,000 control visitors.

692 cells: 327 fail with these draws, 237 strict expected failures (`HEAVY_TAILS`, all heavy
tails with unequal arm sizes or shapes, the limit of note §3.3) and 185 not strict
(`NEAR_TOLERANCE`). The shared-dispersion error, which did not shrink, is gone: the Gamma route's
rate now falls with the sample (12.7% → 5.9% from 2,000 to 160,000 control visitors at σ 0.75 /
1.5, 1 : 0.25) and no longer drops to 0.5%. The heuristic route is at most 7.1% on lognormal data
(was 40.7%), with the lognormality check at a Šidák level per arm (note §9, item 11); what
remains comes from replicates whose check rejects and that go to Welch's test. Lomax data keep
the heavy-tail error on both routes (up to 16.5%). Counts: at most 7.4% (was
16.2%). Results per group in the note's §4.6.

## 9. Order for the other engines

One PR each. Each moves its existing checks into the suite or adds new cells, with report rows:

1. mSPRT (this note).
2. Group-sequential (§5): the C1.8 checks moved into the suite, and the grid widened.
3. Fixed-horizon z-test and relative lift (§6): the C1.5 checks moved, `ci_diff` and
   `ci_relative` tails, one-sided tests and three challengers added.
4. Boschloo (§7): an exact test, so the claim is "at most α", on small n; its intervals too.
5. Continuous metrics (§8): Welch, negative binomial and hurdle models, with tail heaviness
   (lognormal shape) as a grid dimension, and winsorized data.
6. Lin's adjustment.
7. Bayesian decision rules: the false-positive rate of the default decision threshold under the
   null. The calibration of reported probabilities is C1.7, which follows C1.3.

C1.3 and C1.7 both come before A4b.

## 10. Not in scope

- The `power` and `est_beta` fields. They are documented as an optimistic fixed-horizon
  approximation. Their accuracy can be reported later; it is not a claim about errors.
- Confidence sequences for the mSPRT (A6).
- Changes to the mSPRT boundaries or statistic. The audit found nothing to fix in them.
- The fix for the group-sequential defect (§5.3): C1.9, done in its own PR.
- The fix for the fixed-horizon and Boschloo interval defects (§6.4, §7.4): C1.10, in its own PR
  (the fixed-horizon part done, §6.5; Boschloo's intervals open).
- The fix for the continuous-metric defects (§8.4): C1.11, in its own PR right after this slice.
- `detect_outliers`: it flags rows for the caller to drop, and dropping rows is a choice about
  the data that the cells cannot model in general. Winsorizing is covered (§8.2).
- The reduction factor φ of the fixed-horizon test: an input, set to 1 in the cells. Whether a
  given φ is right belongs to the method that estimates it (the Lin and CUPED slices).

## 11. Sources

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Johari, Pekelis & Walsh, *Always valid inference: bringing sequential analysis to A/B testing*, arXiv:1512.04922 (v3, 2019) | Mixture likelihood ratio (eq. 7), threshold 1/α and type I error control (eq. 8, Section 5.2); no lower boundary | Open | ☑ eqs. 7–8 and Section 5.2; Section 6.1 (binary data, plug-in rates) to confirm |

The check is at tier 1, on the arXiv full text, version 3. The roadmap's stage-3 reading list
cites a 2022 journal version with a fourth author; that version was not checked. The
closed form in §4.1 is derived from eq. (7) and can be checked by hand.

## 12. Tests and release

- `tests/calibration/_cells.py`, `tests/calibration/conftest.py` (the report fixture),
  `tests/calibration/test_msprt.py`.
- The `--calibration-report` option in `tests/conftest.py`, and the `calibration` marker in
  `pyproject.toml`.
- The `loser` conclusion text in `generate_sequential_conclusion`, with a test in
  `tests/test_sequential.py`, and the fragment `changes/msprt-futility-wording.fixed.md`.
- Group-sequential: `tests/calibration/test_gsd.py`. Its false-positive checks left
  `tests/test_gsd_boundaries.py`. Test-only, so no changelog fragment; the C1.9 fix brings one.
- Fixed-horizon: `tests/calibration/test_fixed_horizon.py`, with `evaluate_exact` and the `method` and
  `slack` report fields in `_cells.py`. The C1.5 checks left `tests/test_calibration_relative_lift.py`,
  which is gone. Test-only, no changelog fragment.
- Boschloo: `tests/calibration/test_boschloo_exact.py`. Test-only, no changelog fragment.
- Continuous metrics: `tests/calibration/test_continuous_metrics.py`. Test-only, no changelog
  fragment.
- R: notebook 11 (`r_validation/11_exact_calibration.ipynb`) recomputes, in base R, a subset of
  the exact rates of §6 and §7: fixed-horizon false-positive rates and interval tails, Boschloo
  rejection regions (from the definition of the test, with R's own supremum over the nuisance
  rate) and rates, and the Newcombe and MOVER tails.
- R: notebook 12 (`r_validation/12_continuous_calibration.ipynb`) recomputes the continuous
  routes, interval half-widths and caps in base R on data sets drawn by the suite, and simulates
  six cells with R's own draws (§8).
- Released with the next version.

## 13. Decisions

1. **Where it runs.** In the normal test run on every CI job, marked `calibration` so it can be
   run or skipped alone (§3.1). It is cheap (§3.6). Results are kept only in the optional JSON
   report (decision 6). Alternative: a separate CI job or a nightly schedule. Revisit this per
   engine if a later one (Bayesian sampling, Boschloo) is slow.
2. **Tolerance.** 4 MC SE at the nominal value: one-sided for "at most" claims, two-sided for
   "exactly" claims. Conservative results pass and are reported (§3.2–3.3). This keeps the rule of
   the C1.5 and C1.8 checks. Alternative: 3 MC SE, which is tighter but gives more spurious
   failures on new seeds, or an exact binomial test per cell.
3. **Seeds.** Fixed per cell from the cell id, with `FOE_CALIBRATION_SEED` to rerun on fresh draws
   (§3.4). Alternative: a scheduled CI run on a rotating seed.
4. **mSPRT grid.** As in §4.4, including uneven splits, three challengers, one-sample tests and
   ungated reference rows. Alternative: a smaller first grid.
5. **Futility wording.** The futility error at the MDE is gated against β. The `loser`
   conclusion now says the data favour no difference over a difference of the MDE's size, and that
   a smaller effect is not ruled out. This is a `fixed` change in this PR. The status code `loser`
   stays, because renaming it would break callers. Alternative: measure only, and leave the text to
   C1.7(b).
6. **Report.** JSON via `--calibration-report`, one row per cell (§3.5). A10 renders it.
   Alternative: no report until A10.
7. **Order.** C1.3 for all existing engines, then C1.7, both before A4b. Within C1.3, the order of
   §9. Alternative: A4b after the mSPRT PR.
8. **Known defects in the gate.** A cell that fails because of a defect already on the roadmap
   stays in the grid as an expected failure with the item's ID, and the tolerance is unchanged:
   strict when clearly over the tolerance, not strict near it (§3.2). The 41 group-sequential cells of §5.3 point to C1.9, which brings a derivation
   note, the fix, an R check and a `fixed` changelog fragment, as C1.8 did. Alternative: hold the
   group-sequential cells until C1.9 is fixed.
9. **Exact cells.** Where a rate can be computed exactly (the fixed-horizon test on binomial
   counts), the cell computes it exactly and holds it to the band of a 20,000-replicate cell
   (§6.1). The calculation runs in the test suite only, never in the engine. Alternative: simulate
   as for the other engines.
10. **Order after the fixed-horizon slice.** The fixed-horizon defect (§6.4) becomes roadmap item
    C1.10, done after all C1.3 slices, so the work stays in one line. Alternative: C1.10 right away,
    as C1.9 was.
11. **Boschloo grid.** Control visitors 20, 50 and 100, so the module stays near a minute (§7.1).
    Alternative: up to 200, five more minutes per run.
12. **Boschloo's intervals.** Their failing tails are strict expected failures under C1.10, which
    now covers the Newcombe and MOVER intervals of both engines (§7.4). How often the interval and
    the test disagree is a reference row; whether the interval should be derived from the test is
    for C1.10's derivation note. Alternative: a separate roadmap item.
13. **R check of exact rates.** Exact cells get a base-R recomputation of a subset of their rates
    (notebook 11), as the simulated slices got R checks (notebooks 09, 10). Alternative: rely on
    the engine checks inside the cells.
14. **Continuous defects.** The failing continuous cells are strict expected failures under a new
    item, C1.11, covering both defects of §8.4; cells near the tolerance are not strict.
    Alternative: heavy-tail cells as reference rows only, with the engine's wording corrected.
15. **Continuous grid.** As in §8.3: 50 and 200 control rows per transaction, 2,000 and 10,000
    control visitors per visitor, the negative binomial at 200 control rows with one challenger,
    winsorizing at 2,000 visitors, so the module runs in about 2 minutes. Larger samples are
    covered by the per-visitor designs (up to 2,000 buyers an arm). Alternative: up to 1,000
    rows per transaction and three challengers everywhere, about 10 minutes.
16. **Order after the continuous slice.** C1.11 comes right after this slice, starting with the
    per-visitor test, before the remaining C1.3 slices (Lin, Bayesian) and C1.10. This departs
    from decision 10 for this item. Alternative: C1.11 after all C1.3 slices.
17. **R check of simulated rates.** Notebook 12 recomputes the routes on data sets in base R and
    simulates six cells with R's draws, compared within 4 combined MC standard errors; it runs in
    a few minutes. Alternative: R checks of the routes only.
