# Calibration gate (roadmap item C1.3), first engine: mSPRT

Status: **suite, mSPRT and group-sequential cells implemented 2026-12-13**, and the defect of §5.3
fixed by C1.9; **fixed-horizon z-test and Boschloo cells implemented 2026-12-14**, with the
defects of §6.4 and §7.4 (roadmap C1.10; §6.4 fixed 2026-12-15, §6.5); **continuous-metric cells implemented 2026-12-15**, with
the defects of §8.4 (roadmap C1.11; fixed as far as a test of means can be 2026-12-15, §8.5);
**Lin's adjustment and the reduction factor implemented 2026-12-15** (§9), with the defects of
§9.5 (roadmap C1.13; fixed 2026-12-16 except heavy tails, §9.7); **Bayesian decision rules implemented 2026-12-15** (§10), with the defects
of §10.4 (roadmap C1.15; fixed 2026-12-16, §10.7), labels and reliability after C1.7 in §10.8; decisions in §15. The other engines follow, one PR each (§11).

C1.3 makes calibration a build gate. For every estimator, the suite measures a Monte Carlo
false-positive rate on a fixed grid, and coverage too where the method reports an interval. The
build fails when a measurement is outside tolerance. This note defines the suite once (§3) and
fills it engine by engine: the mixture sequential test (mSPRT, §4), the group-sequential test
(§5), the fixed-horizon z-test with its intervals (§6), Boschloo's exact test (§7), the
continuous-metric engine (§8), Lin's adjustment with the reduction factor (§9) and the Bayesian
decision rules (§10).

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
- Every test carries the pytest marker `calibration`, registered in `pyproject.toml`. A plain
  `pytest` skips the suite (`addopts` holds `-m "not calibration"`), and `pytest -m calibration`
  runs it alone. In CI it is its own job, `calibration` in `.github/workflows/test.yml`, with one
  runner per module (decision 1); `tests/test_ci_calibration.py` checks that the job lists every
  module.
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
run without the option writes nothing. In CI each module's runner keeps its file as a job
artifact. A10 turns the files into `docs/validation.md`, a page committed at release time. The
suite stores no results anywhere else and needs no database: it runs in CI on every pull request
and push, and never in a caller's environment.

### 3.6 Cost

The cells are vectorised over replicates. On the maintainer's laptop the 252 mSPRT cells run in
51 s, the 445 group-sequential cells in 91 s and the 870 fixed-horizon tests (880 report rows)
in 13 s, the 784 Boschloo tests in 67 s (both exact, §6.1, §7.1) and the 422 continuous-metric
tests in about 2 minutes (§8.1). After C1.11 the continuous module has
700 tests; it computes its designs in parallel processes (`FOE_CALIBRATION_WORKERS`, default up
to 8; the results do not depend on it, as every design has its own seed) and takes about 2
minutes with 8 processes, about 5½ in one (§8.5).
The 607 Lin and reduction-factor tests take about 70 s with 8 processes (§9.6), and the 332
Bayesian tests about 1¾ minutes (§10.6). Together the modules take about 9 minutes on that laptop, against about 35 s for the rest of the tests, so they
run apart from them (decision 1).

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

R notebook 11 recomputes the regions and rates of a subset of these cells in base R (§14).

### 7.4 Defect: interval tails at small counts

Newcombe's and MOVER's tails are unequal at small counts, most with unequal arms, and the excess
falls on the side that favours the smaller arm: with a small challenger the interval lies above
the truth too often, with a small control below it. The worst one-sided bound misses 9.9% at a
nominal 5% (5% base rate, 20 control and 5 challenger visitors, true lift 10%). The same intervals
are the fallback of `run_synthesis` when both arms are at 0% or 100% (§6.1). Laud (2017), the
source of C1.9, is about equal-tailed intervals and compares Newcombe's hybrid interval; roadmap
item C1.10 now covers these intervals as well. The failing tails were strict expected failures
(`SMALL_COUNTS_INTERVALS`) until the fix of §7.5.

### 7.5 After the fix (C1.10)

`BoschlooEngine` now reports exact unconditional score intervals by the tail method
([derivation note](../derivations/boschloo-intervals.md)). A tail misses the truth where the
exact p-value at the true value is at most the level, so the cells compute that p-value for every
table at once: the tables in score order, cumulative probabilities on a closed grid of 1,000
nuisance rates, maximized. That grid is a lower bound on the engine's supremum (checked at sampled
tables, never above it by more than 10⁻¹⁴), so the cells report at least the accepted set's miss
rate, and a test checks that wherever the engine's interval excludes a truth, the cells count a
miss. The engine's limit search can skip accepted islands narrower than its scan step; the cells
on tails cannot see that, so 36 more cells compute the engine's own two-sided intervals for every
table of the 20 : 5 design. The undefined-`ci_relative` reference row is gone: the interval is
always defined. The module takes about 1½ minutes instead of 67 s.

All 823 tests pass, `SMALL_COUNTS_INTERVALS` (96 entries) is removed, and no interval cell exceeds
its nominal level: two-sided tails at most 2.49% (nominal 2.5%), one-sided at most 4.90% (5%); the
engine's own intervals at 20 : 5 at most 2.39%. Test and `ci_diff` disagree under the null up to
2.86% (reference). Notebook 11 recomputes the tail rates in base R; notebook 16 checks the
intervals themselves.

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
data sets and six cells on R's own draws (§14).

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

## 9. Lin's adjustment and the reduction factor

Status: **implemented 2026-12-15**; decisions 18–22 in §15.

### 9.1 What the engine computes

`run_lin_adjustment` (`foe/frequentist/adjustment.py`) fits, by least squares, the outcome on an
intercept, one dummy per challenger, the covariate centred at its mean over all rows, and the
dummies times the centred covariate. Each challenger's coefficient is its effect at the covariate
mean. The standard error is HC3 (`foe.stats.regression.ols_hc3`). The p-value is a z-test for
the chosen alternative at a Šidák-adjusted α. `ci` is the Wald interval of the effect, and
`ci_relative` is Fieller's interval for the ratio of the arm means at the covariate mean.

The interacted model fits each arm separately, so the arms' HC3 blocks are independent. Per arm
a, with x̄ the mean over all rows, x̄ₐ and ȳₐ the arm's means, Sₐ = Σ(xᵢ − x̄ₐ)² and bₐ the arm's
slope: the fitted mean is mₐ = ȳₐ + bₐ(x̄ − x̄ₐ), the leverage hᵢ = 1/nₐ + (xᵢ − x̄ₐ)²/Sₐ, and
Var(mₐ) = Σ cᵢ² eᵢ²/(1 − hᵢ)² with cᵢ = 1/nₐ + (x̄ − x̄ₐ)(xᵢ − x̄ₐ)/Sₐ. The effect is m₁ − m₀
with variance V₁ + V₀. Fieller's interval contains R exactly when
|m₁ − R m₀| ≤ z √(V₁ + R² V₀), so a tail's miss at the true ratio R₀ is a one-sided rejection of
m₁ − R₀ m₀ = 0. The audit's array version of these formulas matches the engine to a relative
10⁻¹² (estimate and standard error) on 6 data sets, and Fieller's statistic is ±z at the engine's
`ci_relative` bounds to 10⁻¹⁴.

The same module has two other helpers that feed the fixed-horizon test:

- `apply_cuped` returns the CUPED-adjusted outcome column. It runs no test and makes no
  claim about errors.
- `calculate_aggregate_variance_factor` estimates φ from historical daily counts: the observed
  day-to-day variance of the rate over the binomial variance, corrected by n/(n − k). The applied
  factor is floored at 1. `run_synthesis` multiplies its statistic's variance by φ.

The `reduction_factor` field of `ExperimentInput` says φ can also come "from a CUPED variance
ratio".

### 9.2 Source

Lin (2013), arXiv:1208.2301v2, the published version (Annals of Applied Statistics 7(1),
295–318), was checked at tier 1. The covariate is centred at the mean over all subjects (§2.2).
Theorem 2 (§5): under the Neyman model the sandwich variance is "consistent or asymptotically
conservative". Remark (iv): "with a small sample or points of high leverage, the sandwich
estimator can have substantial downward bias". In §7.2 the intervals use 1.96 times an HC0–HC3
standard error (HC3 coverage 95.0–95.1% in its example). The paper does not address binary
outcomes or rare events. FOE's normal reference with HC3 follows the paper.

### 9.3 Audit

The audit used the array version of §9.1, 20,000 replicates per cell, a nominal 5% and one
challenger unless stated otherwise. The one-sided tolerance is 5.62% (§3.3). Data:

- **Normal:** covariate N(0, 1), outcome correlated 0.7.
- **Binary:** covariate = pre-period sessions, Poisson(2); the conversion probability is
  p(1 + x)/3, base rate p.
- **Lognormal:** covariate and outcome lognormal with shape σ, correlation 0.7 on the log
  scale, mean 1.

Splits are challenger : control 1 : 4, 1 : 1 and 4 : 1, at 200, 1,000 and 5,000 control rows.

**Equal arms.** Every outcome keeps α: 4.1–5.3% two-sided and one-sided, including the binary
cells at a 1% base rate with 200 rows an arm (2 expected conversions). Normal data keep α at
every split (4.8–5.4%). With three challengers and equal arms the family-wise rate is 3.6–4.6%.

**Unequal arms.** The test rejects too often in the direction "the smaller arm is lower", and too
rarely in the other. The two-sided rate is near α except at the smallest counts. This is the
skewness of a Wald statistic that §6.4 found for the unpooled z (C1.10). HC3 inflates the
variance, but it does not remove the skew. The worst one-sided rate per cell:

| Outcome | 200 : 50 | 1,000 : 250 | 5,000 : 1,250 | 200 : 800 | 1,000 : 4,000 | 5,000 : 20,000 |
|---|---|---|---|---|---|---|
| Binary, 1% | 19.7% | 12.0% | 7.2% | 15.0% | 7.5% | 6.2% |
| Binary, 5% | 11.9% | 7.1% | 5.7% | 7.5% | 6.1% | 5.3% |
| Binary, 20% | 6.5% | 5.7% | 5.3% | 5.6% | 5.5% | 5.2% |
| Lognormal, σ 1 | 7.8% | 6.9% | 5.7% | 6.6% | 6.2% | 5.1% |
| Lognormal, σ 1.5 | 9.2% | 7.8% | 7.5% | 8.0% | 7.3% | 6.3% |

(Control : challenger rows. The binary 1% cells have 0.5, 2.5 and 12.5 expected conversions in
a 50-, 250- and 1,250-row challenger.) Two-sided, the binary 1% cells reach 13.7% (200 : 800) and
9.9% (1,000 : 250). For binary data the error shrinks with the counts, as in §6.4. For lognormal
data at σ 1.5 it barely moves from 1,000 to 5,000 control rows: this is the heavy-tail limit of
§8.5.

**Interval tails** at a true lift of 10% and 30% (multiplicative), nominal 2.5% a tail. They
fail on the same side as the tests:

- `ci`: binary 1% up to 23.6% (200 : 50) and 9.0% (1,000 : 250); binary 5% up to 8.6%;
  lognormal σ 1.5 up to 7.5%.
- `ci_relative`: binary 1% up to 13.5% (200 : 800) and 8.8% (1,000 : 250); lognormal σ 1.5 up
  to 5.4%.

With equal arms the tails are 1.2–3.0% except in two places, both over the 2.94% band of a
2.5% tail: binary 1% at 200 rows an arm (up to 3.8%, 2 expected conversions), and the upper tail
of `ci` on lognormal σ 1.5 data at a 30% lift (3.2% at 200 and 1,000 rows; `ci_relative` 2.0–2.5%).
There the lift scales the challenger, so the arms' spreads differ and their skews no longer
cancel (§8.4).

**Heterogeneous effects.** Normal data with equal arm means and different slopes: the
challenger's slope is 0 or 1.4 against the control's 0.7. Each tail of `ci` misses 3.2–4.1% at a
nominal 2.5%, at 200 and at 1,000 control rows, so the error does not shrink. The HC3 variance
holds the sample's covariate mean fixed. The estimate m₁ − m₀ is the effect at that sample's
covariate mean, and it moves with x̄ by (b₁ − b₀)(x̄ − μₓ). The variance of the effect in the
population therefore has a further term, (b₁ − b₀)² Var(x̄), that the sandwich omits. Here that
term is about 24% of the variance. Lin's Theorem 2 is a statement about the effect in the
sample (Neyman model), and there the sandwich is conservative. An A/B test is usually read as
the effect in the population the sample came from. With a multiplicative lift the slopes differ
by the lift times the slope: with equal arms, a 30% lift and correlation 0.7 the term is about
2% of the variance, which moves a 2.5% tail by about 0.1 percentage point.

**CUPED variance ratio as φ.** `run_synthesis` tests the *unadjusted* counts. A CUPED ratio
Var(Y_cuped)/Var(Y) = 1 − ρ² < 1 shrinks the variance of a difference whose variance has not
shrunk, so the test's threshold falls to z√φ. The false-positive rate, two-sided at a nominal 5%:

| ρ | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|
| φ = 1 − ρ² | 0.99 | 0.91 | 0.75 | 0.51 | 0.19 |
| Rate | 5.1% | 6.2% | 9.0% | 16.2% | 39.3% |

A φ below 1 is valid only for an estimator whose variance it describes, and `run_synthesis` has
no such estimator. The field's description and `run_synthesis`'s docstring suggest the route, so
the text claims more than the numbers support.

**φ from daily counts.** Under a binomial null (rate 3%, 800–1,200 visitors a day or 1,000 with
one day in ten at 20,000; 14, 28 and 56 days; with and without weekday control), the mean raw φ
over 2,000 replicates is 0.98–1.01. The n/(n − k) correction does what the docstring says. The
applied factor is floored at 1, so φ can only widen `run_synthesis`'s interval. On a binomial
null φ exceeds 1.5 in 11–17% of 14-day histories and 1–2% of 56-day ones, which costs power but
not α.

**Cost.** The audit's array code took about 25 minutes for its 130 cells. Most of that went to
the per-row sums of the 5,000-row designs. Binary outcomes with a whole-number covariate have
sufficient statistics: every quantity of §9.1 depends only on the counts per (x, y) pair. The
cells can draw those counts from a multinomial, and the cost then does not depend on the number
of rows. Continuous outcomes need the rows.

### 9.4 Claims

1. **False-positive rate: at most α**, family-wise, per alternative, for 1 and 3 challengers:
   on normal, binary and lognormal outcomes.
2. **`ci` and `ci_relative`: each tail misses at most α/2** (two-sided) at a true lift of 10%
   and 30%. An unbounded `ci_relative` covers; an undefined one (`None`) is left out, and how
   often it occurs is a reference row.
3. **Heterogeneous slopes: each tail of `ci` misses at most α/2** around the effect in the
   population (decision 20).
4. **φ from daily counts: mean raw φ exactly 1** on binomial histories, with a standard error
   from the spread of φ over the replicates. `run_synthesis` with the applied φ keeps α (at most)
   when the days share a rate shock in both arms.
5. **Reference rows**: the CUPED-ratio route of §9.3, computed exactly.

`apply_cuped` has no claim of its own and gets no cells.

### 9.5 Defects

1. **Unequal arms, skewed outcomes.** The HC3 z-test and its intervals are skewed against the
   smaller arm (§9.3). This is the same defect as C1.10's Wald test. It is serious at small counts
   (19.7% at 0.5 expected conversions, 12.0% at 2.5, 7.2% at 12.5). `run_synthesis` no longer has
   this defect, but its score test needs counts and does not carry over to a regression.
   Roadmap item C1.13 (decision 18); fixed 2026-12-16 (§9.7).
2. **Heavy tails.** On lognormal data at σ 1.5 the error stays at 7.5% at 5,000 : 1,250 rows.
   This is the limit of a test of means that §8.5 and C1.11 recorded (`HEAVY_TAILS`, decision 19).
3. **Population effect with heterogeneous slopes.** The sandwich omits the variance from the
   covariate mean (§9.3), so `ci` undercovers the effect in the population. Fixed 2026-12-16 (§9.7). Roadmap item C1.13
   (decision 20).
4. **Text.** The `reduction_factor` field and `run_synthesis`'s docstring offered a CUPED variance
   ratio as φ. On the unadjusted counts that route exceeds α at any ρ > 0 (16.2% at ρ = 0.7).
   Corrected in this slice (decision 21).

### 9.6 Grid and results

| Dimension | Values |
|---|---|
| Binary outcomes | base rate 1%, 5%, 20%; control rows 200, 1,000, 5,000; drawn as multinomial counts of (sessions, converted), sessions Poisson(2) lumped at 10 |
| Normal and lognormal outcomes | control rows 200, 1,000; lognormal shape 1 and 1.5; correlation 0.7 |
| Challenger : control | 1 : 4, 1 : 1, 4 : 1 |
| Challengers | 1 and 3 (binary: every split; normal and lognormal: 1 : 1) |
| Lift (interval cells, one challenger) | 10%, 30%, on binary and lognormal outcomes |
| Heterogeneous slopes | normal, challenger slope 0 or 1.4 against 0.7, equal means |
| φ, binomial histories | 14, 28, 56 days; flat or spiky traffic; with and without the weekday baseline; rate 3% |
| φ applied | 14 experiment days, 1,000 control visitors a day, splits 1 : 4 and 1 : 1; a shared daily rate shock with log-scale SD 0 or 0.2; φ from 28 earlier days of the same process |
| CUPED ratio as φ | ρ 0.3, 0.5, 0.7; 5% base rate, 2,000 visitors an arm, exact |

| Cells | Count | Result |
|---|---|---|
| False positives, normal | 24 | All pass, 4.2–5.3% |
| False positives, binary, equal arms | 54 | All pass, at most 5.3% |
| False positives, binary, unequal arms | 108 | 38 fail, up to 19.6% with one challenger (200 : 50 rows, 1%) and 23.1% with three (1,000 : 250 each, 1%); at 5,000 : 1,250 rows 7.6% with one and 9.6% with three |
| False positives, lognormal, equal arms | 24 | All pass, at most 5.1% |
| False positives, lognormal, unequal arms | 24 | 11 fail, up to 8.4% (σ 1.5) and 7.7% (σ 1) |
| `ci` tails, binary | 108 | 31 fail, up to 23.6%; two with equal arms (1%, 200 rows, up to 4.0%) |
| `ci_relative` tails, binary | 108 | 21 fail, up to 4.5% |
| `ci` tails, lognormal | 48 | 17 fail, up to 7.1%; one with equal arms (σ 1.5, lift 30%, 3.2%) |
| `ci_relative` tails, lognormal | 48 | 16 fail, up to 5.4% |
| `ci` tails, heterogeneous slopes | 24 | All fail, 3.2–4.1% |
| `ci_relative` undefined (binary 1%, 200 control rows) | 6 | Reference: 14–63% |
| Mean raw φ, binomial histories | 12 | All pass, 0.999–1.008 |
| `run_synthesis` with the applied φ | 12 | All pass: 4.1–4.6% without shocks, 0.1–0.8% with them |
| CUPED ratio as φ | 3 | Reference: 6.1%, 8.9%, 16.2% |

158 of the 603 cells fail: 73 are strict expected failures under C1.13 (`C1_13`: binary outcomes
and heterogeneous slopes), 35 under `HEAVY_TAILS` (lognormal outcomes), and 93 cells of these
outcomes clearly above nominal and within 5 MC standard errors of the tolerance are not strict
(`NEAR_TOLERANCE`; 50 of them fail with these draws). Normal-data cells carry no mark. With
`FOE_CALIBRATION_SEED=1` no unmarked cell fails. The module runs in about 70 s with 8 processes.
`test_arrays_match_the_engine` checks the arrays against `run_lin_adjustment` (estimate,
standard error, p-value, `ci`, `ci_relative`) for every outcome with 1 and 3 challengers and
every alternative; the φ cells check their arrays against `calculate_aggregate_variance_factor`
and `run_synthesis`. R notebook 14 checks the arrays and the engine against `lm` with HC3 in
base R and simulates six cells with R's draws (§14).

### 9.7 After C1.13

C1.13 ([derivation note](../derivations/lin-unequal-arms.md)) tests binary outcomes with a
skewness-corrected score built from the regression, whose intervals invert it, and adds the
covariate mean's variance to every route. The binary cells now evaluate the score: the test at 0,
and a tail misses when the score at the true value is beyond the critical value. The other cells
add the term to the HC3 variance and to Fieller's variances and covariance. Same grid, same
draws:

| Cells | Count | Result |
|---|---|---|
| False positives, normal | 24 | All pass, 4.2–5.3% |
| False positives, binary, equal arms | 54 | All pass, at most 5.2% |
| False positives, binary, unequal arms | 108 | All pass, at most 5.3% with one and with three challengers (was up to 23.1%) |
| False positives, lognormal, equal arms | 24 | All pass, at most 5.0% |
| False positives, lognormal, unequal arms | 24 | 7 fail, up to 7.7% (`HEAVY_TAILS`) |
| `ci` tails, binary | 108 | 2 fail, 3.0% and 3.1% (was up to 23.6%) |
| `ci_relative` tails, binary | 108 | 2 fail, 3.0% and 3.1% |
| `ci` tails, lognormal | 48 | 15 fail, up to 6.6%, all with unequal arms; equal arms at most 2.8% |
| `ci_relative` tails, lognormal | 48 | 16 fail, up to 4.7% |
| `ci` tails, heterogeneous slopes | 24 | All pass, 2.3–2.7% (was 3.2–4.1%) |
| `ci_relative` undefined (binary 1%, 200 control rows) | 6 | Reference: 12.8–13.8% (no control conversions; was 14–63%) |

The four binary tails that fail are the upper side at a 30% lift with a 1 : 4 split, about 3
expected conversions in the challenger, within 5 MC standard errors of the band
(`NEAR_TOLERANCE`). `C1_13` is gone; `HEAVY_TAILS` holds 31 lognormal cells and `NEAR_TOLERANCE`
80 cells of every outcome, recomputed by the rule of §9.6. With `FOE_CALIBRATION_SEED=1` no
unmarked cell fails. The module still runs in about 70 s. R notebook 17 rebuilds the score in base
R and simulates four binary cells on R's draws; notebooks 01, 08 and 14 check the covariate
mean's term.

## 10. Bayesian decision rules

Status: **implemented 2026-12-15**; decisions 23–28 in §15.

### 10.1 What the engine computes

`BayesianEngine.run_probability_analysis` (`foe/bayesian/engine.py`) gives every arm the same
Beta prior, Beta(1, 1) unless the caller passes another, and draws 100,000 values from each arm's
Beta posterior. `prob_beat_control` is the share of draws in which the challenger's rate exceeds
the control's, and `prob_being_best` the share in which it is the highest. With a lift prior
(`get_lift_prior`: a normal prior on log(p₁/p₀), centred at log(1 + expected lift), with standard
deviation 0.10, 0.25 or 1.00 for "narrow", "medium" and "wide") each draw is weighted by the
prior's density of every challenger's log lift, and the probabilities are weighted shares. The
result reports the Kish effective sample size of the weights, and `mc_margin(p, ess)` returns
1.96 √(p(1 − p)/ess) as "the half-width of an approximate 95% interval for the Monte Carlo
error".

The conclusion text has three rules:

| Rule | Text |
|---|---|
| `prob_beat_control` ≥ 0.95 | "Strong Winner … You can confidently roll this out." |
| `prob_beat_control` ≤ 0.10 | "Clear Loser … It is recommended to discard this variant." |
| otherwise | "Inconclusive … Collect more data." |

`run_monetary_projection` uses the same posterior (its Beta prior defaults to the business case's
`alpha_prior` and `beta_prior`, 1 and 1), values each draw's rate difference at the arms' AOVs,
and adds a fourth rule: when the expected upside exceeds three times the expected risk it
returns "Asymmetric Bet … Consider rolling out if you have a high risk tolerance".

`get_informed_beta_prior` (`foe/core/priors.py`) turns history into Beta(h·k + 1, (1 − h)·k + 1),
with h the historical rate and k = weight × historical visitors pseudo-observations. The caller
gives that prior to every arm.

`prob_beat_control` for given counts is an integral, ∫ f₁(p) F₀(p) dp for Beta densities, and
with a lift prior a two-dimensional one (over p₀ and t = log(p₁/p₀), split at t = 0). The
audit computes it by Gauss–Legendre quadrature. It matches the engine to within the engine's
Monte Carlo error at 2,000,000 draws on ten count pairs, with and without a lift prior. The
rule's rate under the null is then exact: P rises with the challenger's count, so for each
control count a bisection finds the smallest challenger count that crosses 0.95, and the rate
is a sum over the binomial distribution of the control count. With three challengers of equal
size the challengers are independent given the control count, so the family-wise rate is exact
too (flat and informed priors only: a lift prior's weight couples the challengers).

### 10.2 Claims the engine makes

The engine makes no frequentist promise: the probabilities are posterior statements, and their
calibration under the prior is C1.7(a). The text makes one. "You can confidently roll this out"
at 0.95 reads as a decision rule with a 5% error, and with a flat prior and one challenger the
rule is close to a one-sided test at 5% (below). The audit measures the rule under the null:
equal rates in every arm, so every "Strong Winner" is a false positive. The cells are exact and
are held to the band of a 20,000-replicate cell (decision 9): 5.62% one-sided.

### 10.3 Audit

**Flat prior, one challenger.** With equal arms the rule fires in 4.7–5.0% of null experiments
from 1,000 visitors an arm up, and less often below (2.4% at 200 and 0.1% at 50 visitors with a
1% base rate). With unequal arms the
smaller arm wins too often:

| Base rate | 50 : 12 | 200 : 50 | 1,000 : 250 | 5,000 : 1,250 | 20,000 : 5,000 |
|---|---|---|---|---|---|
| 1% | 7.1% | 8.4% | 6.2% | 6.0% | 5.5% |
| 5% | 7.2% | 6.9% | 5.8% | 5.4% | 5.2% |
| 20% | 5.8% | 5.6% | 5.3% | 5.1% | 5.1% |

(Control : challenger visitors.) When the challenger is the larger arm the rule fires less often
(0–5.0%), and the control would win too often in the same way: P ≤ 0.05 happens in 8.4% of
experiments at 50 : 200 and a 1% base rate, 6.1% at 200 : 800. The cause is the prior, not the
draws: Beta(1, 1) has its mean at 50%, and it moves the posterior mean of an arm with fewer
visitors further towards it. At low base rates that lifts the smaller arm. Under Jeffreys's
Beta(½, ½) the same cells give 5.0–5.7% at a 5% base rate and at most 6.0% at 1% (from 2.5
expected conversions in the smaller arm up); a near-improper Beta(0.05, 0.05) overshoots the
other way (36% at 200 : 50, 1%). Which prior removes the skew is for the fix (§10.4).

**Three challengers.** The 0.95 threshold applies to each challenger, with no correction, so
the chance that at least one is called a "Strong Winner" under the null is 10.9–11.8% with equal
arms from 1,000 visitors an arm up, and up to 19.0% when the challengers are the smaller arms (200 : 50
each, 1%).

**"Clear Loser".** P ≤ 0.10 happens in 9.5–10.0% of null experiments with equal arms from 1,000 visitors an
arm up, and up to
14.4% when the challenger is the larger arm (200 : 800, 1%). Discarding a variant that is no
worse costs nothing in expectation, and the rule claims no error rate.

**Lift prior centred at 0.** Narrow and medium priors shrink the lift towards 0, so the rule
fires less often: at most 4.0% (narrow) and 4.8% (medium) on a grid of 1% and 5% base rates,
200 to 20,000 control visitors and the three splits. The wide prior gives at most 5.3% (1%,
20,000 : 5,000), within the band. The flat prior's skew is still there underneath, but the
centred prior pulls against it.

**Lift prior centred elsewhere.** The prior alone moves the rate, as `prior_prob_positive_lift`
documents. Under the null: +5% medium at most 5.1%; +10% medium up to 5.7%; +10% narrow up to
9.4% (5% base rate, 20,000 : 5,000); +20% narrow 13–100%. The +20% narrow prior alone gives
P(lift > 0) = 0.966, above the threshold, so with little data the engine reports a "Strong
Winner" that the data did not produce (every null experiment at 200 : 50 and a 1% base rate,
94% at 5%).

**Informed prior shared by the arms.** The mechanism of the flat prior, with the prior's mean
near the true rate but k pseudo-observations instead of 2. When the true rate equals the
historical rate h, the rule fires less often (at most 4.6%). When the rate has moved since the
history was taken, the arm with fewer visitors is pulled towards h, and a "Strong Winner" appears
from the drift alone. History rate 3%:

| k | True rate | 5,000 : 1,250 | 20,000 : 5,000 | 50,000 : 12,500 |
|---|---|---|---|---|
| 1,000 | 2.7% | 3.8% | 5.6% | 5.7% |
| 5,000 | 2.7% | 0.9% | 6.1% | 8.0% |
| 10,000 | 2.7% | 0.1% | 5.7% | 10.4% |
| 10,000 | 2% | 7.9% | 80.2% | — |
| 100,000 | 2% | 0.0% | 55.7% | — |

When the true rate is above h the larger arm wins instead (at 3.3% and k = 10,000, the control
is called better at P ≤ 0.05 in 9.5% at 50,000 : 12,500; at 4%, k = 100,000 and 20,000 : 80,000
the challenger wins in every experiment). k = 10,000 is `get_informed_beta_prior`'s default weight of 0.1 on
100,000 historical visitors. With equal arms the drift cancels and the rule is conservative.

**Monte Carlo margin.** Over 400 seeds per count pair, the share of seeds whose
`prob_beat_control` lies within `mc_margin` of the exact value, at a nominal 95% (Monte Carlo
SE of the share 1.1%): 94.3% with a flat prior; 92.5% and 95.5% with a narrow prior centred at 0;
93.0%, 87.7% and 75.5% with narrow priors at +10% and +20% whose centre the data contradict. In
the worst case (20,000 visitors an arm, 1,000 against 900 conversions, +10% narrow) the Kish
effective sample size is 61,000 of 100,000, which implies a Monte Carlo SD of 0.00079; the SD
over the seeds is 0.00135. Kish's formula assumes the weights are unrelated to the quantity
estimated. Here the prior's weight is largest where the challenger wins, so the variance of the
weighted share, Σ wᵢ²(1[winᵢ] − P̂)² for normalised weights, is larger than P̂(1 − P̂)/ess. The
absolute error is small at these sizes (0.003 at most), but the stated 95% is not met.

**Monetary rules.** With equal rates and AOVs (1% and 5%, 1,000 to 5,000 visitors, three splits,
2,000 replicates of the engine at 20,000 simulations), "Strong Winner" fires in 3.6–5.7% (Monte
Carlo SE 0.5%), "Asymmetric Bet" in 21.8–32.4%, and together they suggest a roll-out in 25–37% of
null experiments; "Clear Loser" in 7.5–10.7%. Upside three times the risk is the posterior's
statement, true under the flat prior; it is not an error rate.

**Cost.** The flat-prior sweep (90 designs, three rules each) took 60 s. The lift-prior sweep
(168 designs) took 21 minutes with 96 × 96 quadrature nodes per pair, in one process.

### 10.4 Defects

1. **A shared level prior favours the smaller arm.** Every arm gets the same Beta prior, and an
   arm with fewer visitors is pulled further towards that prior's mean. When the mean is far
   from the true rate the smaller arm is favoured (low base rate) or penalised (rate above the
   mean). With the default Beta(1, 1) this inflates the "Strong Winner" rate to 8.4% at 0.5
   expected conversions and 6.0–6.2% at 2.5–12.5; with an informed prior built from history whose
   rate has drifted by a tenth it reaches 10%, by a third 80%. A prior on the common rate and the
   lift instead of on each arm's rate, or a prior with less pull, removes the mechanism; which,
   and how the informed prior carries over, is for a design note. New roadmap item C1.15
   (decision 24).
2. **`mc_margin` under a lift prior.** The Kish effective sample size understates the Monte Carlo
   error when the weights depend on the event, so the margin covers 75.5% instead of 95% in the
   worst case. A margin per quantity from the weighted variance fixes it. C1.15 (decision 26).
3. **Text.** "Strong Winner … You can confidently roll this out" appears when the prior alone
   exceeds 0.95 (+20% narrow) and, with three challengers, for at least one challenger in 11–12% of
   null experiments. The rates go into the docstrings and the risk-flags page in this slice; a
   flag for a prior-driven result is C7.5's `prior_sensitive`, and the conclusion texts are checked
   against their fields by C1.7(b) (decision 25).

### 10.5 Claims

1. **"Strong Winner" at most 5% per challenger** under the null, exact, with the flat prior and
   lift priors centred at 0 (narrow, medium, wide), one challenger. A challenger's own rate among
   three equals the one-challenger rate (the arms are exchangeable given the control), so the
   three-challenger designs add only the family-wise reference row.
2. **Informed prior: "Strong Winner" at most 5%** under the null when the rate has drifted from
   the history (decision 24).
3. **`mc_margin`: exactly 95%** coverage of the exact `prob_beat_control`, over seeds of the
   engine, for flat and lift priors (decision 26).
4. **Reference rows**: the family-wise rate with three challengers, "Clear Loser", lift priors
   centred away from 0, the informed prior without drift, and the monetary rules (decision 25).
5. **Quadrature matches the engine**: the quadrature against `run_probability_analysis` within
   the engine's Monte Carlo error.

### 10.6 Grid and results

| Dimension | Values |
|---|---|
| Flat prior | base rate 1%, 5%, 20%; control visitors 50, 200, 1,000, 5,000, 20,000; challenger : control 1 : 4, 1 : 1, 4 : 1; 1 and 3 challengers |
| Lift prior | centred at 0 (narrow, medium, wide; claims) and +5% medium, +10% medium, +10% narrow, +20% narrow (reference); base rate 1% and 5%; control visitors 200, 1,000, 5,000, 20,000; the three splits; one challenger |
| Informed prior | history 3%; k 1,000 and 10,000; true rate 2.7%, 3%, 3.3%; control visitors 5,000, 20,000, 50,000; the three splits |
| Monte Carlo margin | six count pairs (flat; narrow at 0 near the threshold and at 200,000 visitors an arm; narrow at +10% and +20% against the data, and +10% at 200,000); 2,000 seeds each, so the band is 93.05–96.95% |
| Monetary rules | 1% and 5%; control : challenger 1,000 : 1,000, 5,000 : 1,250, 5,000 : 5,000, 1,250 : 5,000; 2,000 replicates of the engine at 20,000 simulations |

| Cells | Count | Result |
|---|---|---|
| "Strong Winner", flat prior | 45 | 8 fail, all with the challenger at a quarter of the control: up to 8.4% (1%, 200 : 50) |
| "Strong Winner", lift prior centred at 0 | 72 | All pass, at most 5.25% (wide, 1%, 20,000 : 5,000) |
| "Strong Winner", informed prior | 54 | 5 fail, up to 10.4% (k 10,000, true rate 2.7%, 50,000 : 12,500) |
| `mc_margin` coverage | 6 | 3 fail: 77.1% (+10% narrow against the data), 87.8% (+20%), 91.5% (+10% at 200,000 an arm); narrow at 0: 93.2% and 94.3%; flat 95.6% |
| "Strong Winner", lift prior away from 0 | 96 | Reference: 0–100% (+20% narrow) |
| "Clear Loser", flat prior | 45 | Reference: 0–14.4% |
| "Strong Winner" family-wise, three challengers | 45 | Reference: 0–19.0% |
| Monetary rules | 24 | Reference: "Strong Winner" 3.7–5.7%, "Asymmetric Bet" 21.2–31.6%, "Clear Loser" 8.3–11.8% |

16 of the 387 report rows fail. The 13 exact cells and the two margin cells far past the
tolerance are strict expected failures under C1.15 (`C1_15`). Three margin cells under a narrow
lift prior are within 5 MC standard errors of the tolerance and not strict (`NEAR_TOLERANCE`; one
fails with these seeds). The exact cells do not depend on the seed. With `FOE_CALIBRATION_SEED=1`
no unmarked cell fails. The quadrature uses 64 nodes for the flat and informed priors, and for
the lift prior 64 nodes in log p₀ times 64 in t per sign of t, with t limited to where the prior's
weight is above e⁻⁷² (12 standard deviations). Against base R it agrees to 10⁻⁹; the audit's
version (in p₀, with t over arm 1's whole range) was off by up to 0.005 when an arm has no
conversions, far from the thresholds, so no rate moved. The module runs in about 1¾ minutes with
8 processes.
`test_quadrature_matches_the_engine` checks the quadrature against `run_probability_analysis` at
1,000,000 draws for the flat, informed and lift priors, and `test_crossing_matches_a_full_scan`
checks the bisection against every challenger count. R notebook 15 (138 checks, about 30 s)
recomputes `prob_beat_control` on 48 count pairs, the decision regions and rates of nine designs,
and three cells on R's own draws, in base R (§14).

### 10.7 After C1.15

C1.15 ([derivation note](../derivations/bayesian-priors.md)) gives every challenger's log lift a
normal prior, N(0, 1) unless the caller passes one; splits history (`history=`) between the arms
in proportion to their visitors; and reports a Monte Carlo standard error per probability from the
self-normalised importance-sampling variance (Owen, eq. (9.9)). The cells follow:

- The flat-prior cells are cells of the default prior: the two-dimensional quadrature with
  m = 0, s = 1.
- The informed cells use the split prior on a wider grid: history 3%; k 1,000, 10,000 and
  100,000; true rate 2%, 2.7%, 3%, 3.3% and 4%; control visitors 5,000, 20,000 and 50,000; the
  three splits.
- The pre-C1.15 shared informed prior (what `get_informed_beta_prior` given as `beta_prior` still
  does) stays as reference rows, now with the default lift prior: k 10,000, true rate 2.7% and
  3.3%, 20,000 and 50,000 control visitors, splits 1 : 4 and 4 : 1.
- The margin cells use `mc_margin(se=prob_beat_control_mc_se)`. Each cell's 2,000 engine seeds
  are a block of their own, so `FOE_CALIBRATION_SEED` moves to a disjoint block. Before, the seeds
  were consecutive from the cell's seed, and an offset of 1 reran 1,999 of the 2,000.
- The family-wise rows with three challengers are gone. The lift prior links the challengers
  through the control's rate, so the rate is no longer a product of one-challenger rates. Engine
  simulation (4,000 null experiments each, Monte Carlo SE 0.5%) gives 10.5% at 1,000 visitors an
  arm and 11.3% at 5,000, at a 5% base rate.
- The crossing search bisects every eighth control count over the challenger's support and the
  counts between them within their neighbours' crossings, which bracket theirs because P falls as
  the control count rises. The rates are identical to the full bisection on every cell, and
  `test_crossing_matches_a_full_scan` checks both directions, with the split prior too.

| Cells | Count | Result |
|---|---|---|
| "Strong Winner", default prior | 45 | All pass, at most 5.25% (1%, 20,000 : 5,000; was up to 8.4% without a lift prior) |
| "Strong Winner", lift prior centred at 0 | 72 | All pass, at most 5.25% (wide, the default) |
| "Strong Winner", history split by visitors | 135 | All pass, at most 5.02% (k 1,000), 4.67% (k 10,000) and 2.95% (k 100,000); was up to 10.4% at k 10,000 and 80% at a true 2% |
| `mc_margin` coverage | 6 | All pass, 94.6–96.05% (was down to 77.1%); with `FOE_CALIBRATION_SEED=1` 94.4–95.25% |
| "Strong Winner", shared informed prior | 8 | Reference: 0.07–10.4% |
| "Strong Winner", lift prior away from 0 | 96 | Reference: 0–100% (+20% narrow) |
| "Clear Loser", default prior | 45 | Reference: 0–10.6% |
| Monetary rules | 24 | Reference: "Strong Winner" 3.1–5.4%, "Asymmetric Bet" 21.0–31.8%, "Clear Loser" 7.1–11.2% |

No cell is an expected failure: `C1_15` and `NEAR_TOLERANCE` are empty. The module has 420 tests
and 431 report rows and runs in about 2¼ minutes with 8 processes (the default prior moves the
flat and informed designs onto the two-dimensional quadrature; on a smaller history grid the
module took 3¾ minutes before the two-pass search and 2 minutes after it). R notebook 15 is rebuilt for the new priors (146 checks, about 45 s), notebook 18
checks the history split and the standard error on R's own draws (33 checks, about 10 s), and
notebook 03 checks the engine's default prior (48 checks).

### 10.8 Labels and reliability after C1.7

C1.7 ([design note](calibrated-statements.md)) renamed the rules in the conclusion texts and
kept their thresholds: `prob_beat_control` ≥ 0.95 is "Likely better" (was "Strong Winner"),
≤ 0.10 "Likely worse" (was "Clear Loser"), and the monetary "Asymmetric Bet" rule is gone; its
results are "Inconclusive", whose text quotes the expected gain and loss. The claim ids of this
module follow: `likely_better_rate`, `likely_worse_rate`, `monetary_likely_better` and
`monetary_likely_worse` (was `strong_winner_rate`, `clear_loser_rate` and three monetary ids).
The rates of §10.6 and §10.7 are unchanged. The tables above keep the names used when they were
measured.

A second module, `test_bayesian_reliability`, checks that the probabilities are calibrated under
the prior in use: seven designs (flat prior with three arms and with 200 : 50 visitors; history
3% with narrow and medium priors, with equal arms and 1 : 4 splits both ways, and three arms with
a prior centred at +5%), 4,000 experiments each, every bin with at least 30 reports within 4
standard errors of its mean (108 gated bins, the largest deviation 2.5 standard errors), and
`prob_being_best` with three arms. Eight worlds of small effects the prior does not describe are
reference rows: reports of 95% or more are right in 66% of experiments with true lifts of about
±2% at 5,000 visitors an arm. About 40 s with 8 workers. R notebook 19 checks both in base R.

## 11. Order for the other engines

One PR each. Each moves its existing checks into the suite or adds new cells, with report rows:

1. mSPRT (this note).
2. Group-sequential (§5): the C1.8 checks moved into the suite, and the grid widened.
3. Fixed-horizon z-test and relative lift (§6): the C1.5 checks moved, `ci_diff` and
   `ci_relative` tails, one-sided tests and three challengers added.
4. Boschloo (§7): an exact test, so the claim is "at most α", on small n; its intervals too.
5. Continuous metrics (§8): Welch, negative binomial and hurdle models, with tail heaviness
   (lognormal shape) as a grid dimension, and winsorized data.
6. Lin's adjustment and the reduction factor (§9): binary, normal and lognormal outcomes, intervals,
   heterogeneous slopes, φ from daily counts and as applied by the fixed-horizon test.
7. Bayesian decision rules (§10): the false-positive rate of the default decision threshold under
   the null, exact, with flat, lift and informed priors, and the Monte Carlo margin. The
   calibration of reported probabilities is C1.7, which follows C1.3.

C1.3 and C1.7 both come before A4b.

## 12. Not in scope

- The `power` and `est_beta` fields. They are documented as an optimistic fixed-horizon
  approximation. Their accuracy can be reported later; it is not a claim about errors.
- Confidence sequences for the mSPRT (A6).
- Changes to the mSPRT boundaries or statistic. The audit found nothing to fix in them.
- The fix for the group-sequential defect (§5.3): C1.9, done in its own PR.
- The fix for the fixed-horizon and Boschloo interval defects (§6.4, §7.4): C1.10, in two PRs
  (§6.5, §7.5).
- The fix for the continuous-metric defects (§8.4): C1.11, in its own PR right after this slice.
- `detect_outliers`: it flags rows for the caller to drop, and dropping rows is a choice about
  the data that the cells cannot model in general. Winsorizing is covered (§8.2).
- The reduction factor φ of the fixed-horizon test: an input, set to 1 in the fixed-horizon
  cells. φ from daily counts and the CUPED-ratio route are measured in §9.
- The fixes for Lin's adjustment (§9.5, defects 1 and 3): C1.13, in its own PR (§9.7).
- The fixes for the Bayesian engine (§10.4, defects 1 and 2): C1.15, in its own PR (§10.7).
- A correction of the "Strong Winner" rule for several challengers, and the conclusion texts:
  C1.7(b). A flag for a result driven by the lift prior: C7.5's `prior_sensitive`.
- The calibration of the reported probabilities under the prior: C1.7(a).
- A risk flag for a `reduction_factor` below 1: a new code, so it is on A1's list.
- `apply_cuped`: a transform with no claim about errors (§9.4).

## 13. Sources

| Source | Used for | Access | ☐/☑ |
|---|---|---|---|
| Johari, Pekelis & Walsh, *Always valid inference: bringing sequential analysis to A/B testing*, arXiv:1512.04922 (v3, 2019) | Mixture likelihood ratio (eq. 7), threshold 1/α and type I error control (eq. 8, Section 5.2); no lower boundary | Open | ☑ eqs. 7–8 and Section 5.2; Section 6.1 (binary data, plug-in rates) to confirm |
| Lin, *Agnostic notes on regression adjustments to experimental data: reexamining Freedman's critique*, Annals of Applied Statistics 7(1), 2013; arXiv:1208.2301v2 | Interacted estimator centred at the full-sample mean (§2.2), sandwich variance consistent or asymptotically conservative under the Neyman model (Theorem 2, §5), small-sample remark (iv), normal reference and HC3 in the simulation (§7.2) | Open | ☑ tier 1, arXiv v2 = published version |

The check is at tier 1, on the arXiv full text, version 3. The roadmap's stage-3 reading list
cites a 2022 journal version with a fourth author; that version was not checked. The
closed form in §4.1 is derived from eq. (7) and can be checked by hand.

## 14. Tests and release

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
- Lin's adjustment and the reduction factor: `tests/calibration/test_lin_adjustment.py`; `evaluate`
  in `_cells.py` takes a standard error for cells whose estimate is a mean (the mean raw φ). The
  text of `ExperimentInput.reduction_factor`, `run_synthesis` and `apply_cuped` (decision 21),
  the regenerated `ExperimentInput` schema, the known error rates of Lin's adjustment in its
  docstring and on the risk-flags page (decision 19), and the fragment
  `changes/reduction-factor-cuped-guidance.fixed.md`.
- R: notebook 14 (`r_validation/14_lin_calibration.ipynb`) checks the suite's arrays and
  `run_lin_adjustment` against `lm` with HC3 in base R on twelve data sets, φ against its
  definition, the CUPED-ratio rates exactly, and simulates six cells with R's own draws (§9).
- Bayesian decision rules: `tests/calibration/test_bayesian_rules.py`. The known error rates in
  the docstrings of `BayesianEngine`, `mc_margin` and `get_informed_beta_prior` and on the
  risk-flags page (decision 25), and the
  fragment `changes/bayesian-decision-rule-rates.fixed.md`.
- R: notebook 15 (`r_validation/15_bayesian_calibration.ipynb`) recomputes `prob_beat_control`
  in base R by numerical integration, the decision regions of a subset of designs and their
  exact rates (§10).
- Released with the next version.

## 15. Decisions

1. **Where it runs.** In CI, in its own job on every pull request and push: one runner per module,
   on one Python version, so the slowest module (about 2 minutes) sets the wall time. A plain
   `pytest` skips it; `pytest -m calibration` runs it (§3.1). With six modules the suite takes
   about 7 minutes of the 9½ that the whole test run took, and ran on all five test jobs (four
   Python versions and the minimum versions). One environment also keeps the strict expected
   failures to the NumPy version they were measured on (§3.4). Results are kept only in the JSON
   reports, one artifact per module (decision 6). Alternatives: in the normal test run of every
   job, as for the first slices; a nightly schedule.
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
   §11. Alternative: A4b after the mSPRT PR.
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
12. **Boschloo's intervals.** Their failing tails were strict expected failures under C1.10, which
    covered the Newcombe and MOVER intervals of both engines (§7.4); fixed in §7.5. How often the interval and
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
18. **Lin's adjustment with unequal arms.** The skew of the HC3 z-test against the smaller arm
    (§9.5, defect 1) becomes roadmap item C1.13, a fix from its own derivation note, as C1.9,
    C1.10 and C1.11 were; the failing binary cells are strict expected failures (`C1_13`) and
    the cells near the tolerance are not strict. Alternative: reference rows and documentation
    of the rates only.
19. **Lin's adjustment on heavy tails.** The failing lognormal cells are strict expected failures
    in `HEAVY_TAILS`, the limit of a test of means recorded by C1.11; the rates are in the
    docstring of `run_lin_adjustment` and on the risk-flags page, as for the continuous engine
    (decision 14). Alternative: under C1.13.
20. **Estimand of Lin's adjustment.** The effect in the population the sample came from, which
    is how an A/B test is read. The sandwich variance then lacks the covariate mean's term
    (b₁ − b₀)ᵀ Σₓ (b₁ − b₀)/N; adding it is part of C1.13, from its derivation note with
    sources still to be found at tier 1 or 2. The heterogeneous-slope cells are claims and strict
    expected failures until then. Alternative: the effect at the sample's covariate mean, as in
    Lin's Theorem 2, stated in the docstring and measured against (b₁ − b₀)·x̄ per replicate.
21. **CUPED ratio as φ.** The text that offered a CUPED variance ratio as `reduction_factor` is
    corrected in this slice (field description, `run_synthesis` and `apply_cuped` docstrings,
    regenerated schema, a `fixed` fragment): φ below 1 is valid only when the variance of the
    tested difference is smaller, and Lin's adjustment is the way to use a pre-period covariate.
    The route stays as exact reference rows. A risk flag for φ below 1 is a new code and goes to
    A1's list. Alternative: the flag in this slice.
22. **Lin grid and cost.** Binary cells from multinomial counts of (sessions, converted) at 200,
    1,000 and 5,000 control rows, whose cost does not depend on the rows; normal and lognormal
    cells at 200 and 1,000 rows, in parallel processes (`FOE_CALIBRATION_WORKERS`). The module
    runs in about 70 s. Lognormal data at larger sizes are covered by the continuous module.
    Alternative: 5,000-row continuous cells as well, about 10 minutes.
23. **Bayesian claims.** The "Strong Winner" rule is gated at most 5% per challenger under the
    null, with the flat prior and with lift priors centred at 0, in exact cells held to the band
    of a 20,000-replicate cell (§10.2, decision 9). The probabilities are posterior statements,
    but the conclusion text reads as a decision rule with a 5% error, and with the flat prior and
    equal arms the rule meets it. Alternative: reference rows only, leaving the probabilities to
    C1.7.
24. **Shared level prior.** The skew of §10.4, defect 1, becomes roadmap item C1.15, a fix from
    its own design note with an R check, released as a fix. The cells over the tolerance (flat
    prior with unequal arms, informed prior after drift) are strict expected failures, `C1_15`;
    the cells near it are not strict. Candidate directions, none checked against a source yet:
    a prior on the common rate and the lift instead of on each arm, Jeffreys's prior as the
    default, and for the informed prior, history on the control only or on the common rate.
    C1.15 comes after C1.13 and before C1.7, which measures the same probabilities and should
    see the fixed prior. Alternative: reference rows and documented rates only.
25. **Several challengers, priors away from 0, monetary rules.** Reference rows. The family-wise
    "Strong Winner" rate with three challengers (10.9–19.0%), the rates under lift priors centred
    away from 0, and the "Asymmetric Bet" rate (21.8–32.4%) go onto the risk-flags page in this
    slice, with a summary in the docstrings of `BayesianEngine` and `mc_margin` (the module's
    size limit leaves no room for the rates in every function's docstring). No correction for several challengers: the conclusion texts
    are C1.7(b)'s, and a flag for a prior-driven result is C7.5's `prior_sensitive`.
    Alternative: gate the family-wise rate, which needs a corrected threshold now.
26. **Monte Carlo margin.** `mc_margin` is gated at exactly 95% coverage of the exact
    `prob_beat_control` over seeds of the engine. The cells that fail with a lift prior the data
    contradict are strict expected failures under C1.15, whose fix gives a margin per quantity
    from the weighted variance. Alternative: fix it in this slice, which changes a public
    helper's arguments.
27. **Bayesian grid and cost.** As in §10.6: exact cells for the flat, informed and lift priors
    (lift priors with one challenger, since their weight couples the challengers), seeds of the
    engine for the margin, and engine draws for the monetary rules as reference rows; about 2
    minutes with 8 processes. Alternative: lift-prior cells from engine draws, with three
    challengers.
28. **R check of the Bayesian slice.** A new notebook 15 recomputes `prob_beat_control` in base R
    by numerical integration (`integrate`, nested for the lift prior) on count pairs from the
    grid, the decision regions for a subset of designs and their exact rates. Alternative: no R
    notebook, as the cells already compare the quadrature with the engine.
