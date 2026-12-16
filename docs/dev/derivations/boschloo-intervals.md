# Exact unconditional intervals for Boschloo's engine (roadmap item C1.10, second step)

Status: **implemented 2026-12-16**; decisions in §9.

`BoschlooEngine` reported an exact p-value (Boschloo's test) next to two approximate intervals:
Newcombe's hybrid score interval for the difference (`ci_diff`) and MOVER-Wilson on the log scale
for the ratio (`ci_relative`). At the engine’s sample sizes their tails are unequal: 96 tail cells
of the calibration suite were strict expected failures (`SMALL_COUNTS_INTERVALS` in
`tests/calibration/test_boschloo_exact.py`), up to 9.89% one-sided against 5%. The first step of
C1.10 (`fixed-horizon-score.md`, decision 6) left the engine's intervals unchanged: the
skewness-corrected score intervals (SCAS) of `run_synthesis` removed most of those cells but swung
around α at small counts. This note replaces both intervals with exact unconditional intervals by
the tail method (Chan & Zhang 1999, as given by Agresti & Min 2001 and Hawila & Berg 2021): each
tail has probability at most α/2 at every parameter value, by construction, up to accepted
islands narrower than the limit search's scan step (§3.4: largest measured excess 0.02 percentage
points).

## 1. Audit

### 1.1 What the engine computes

- `p_value`: scipy's Boschloo test, a supremum over the common rate of the probability of tables
  whose Fisher one-sided p-value is at most the observed one (32 sampling points). Two-sided: twice the smaller one-sided p-value. α is Šidák-adjusted over the
  challengers.
- `ci_diff`: `newcombe_interval` (Wilson limits per arm, combined by MOVER), at the same α and
  alternative; one-sided bounds at α with the open side at ±∞.
- `ci_relative`: `compute_mover_relative_interval`, `None` when either arm has no conversions
  (risk flag `relative_interval_undefined` when the control has conversions).
- Refuses an arm above `max_visitors_per_arm` (1,000) and any `reduction_factor` other than 1.

### 1.2 Findings

Exact rates on the calibration grid: control 20, 50, 100 visitors; challenger : control 1 : 4,
1 : 1, 4 : 1; base rates 1%, 5%, 20%; lifts 0, 10%, 30%. Each interval is computed once for every
table of a design and the miss rate is weighted by the binomial probabilities, held to the band of
a 20,000-replicate cell (2.94% at 2.5% a tail, 5.62% at 5%). 162 cells per measure and side:

| Interval | Two-sided tails over the band (max) | One-sided over the band (max) |
|---|---|---|
| `ci_diff`, Newcombe (today) | 28 (4.14%) | 29 (9.89%) |
| `ci_relative`, MOVER (today) | 22 (4.17%) | 17 (6.88%) |
| `ci_diff`, SCAS | 1 (2.98%) | 17 (7.17%) |
| `ci_relative`, SCAS | 2 (2.98%) | 10 (8.16%) |
| `ci_diff`, exact unconditional (§3) | 0 (2.49%) | 0 (5.03%) |
| `ci_relative`, exact unconditional (§3) | 0 (2.49%) | 0 (5.03%) |

The 96 cells of the first two rows are exactly the 96 entries of `SMALL_COUNTS_INTERVALS`. The
exact rows use a 100-point grid over the nuisance rate, which underestimates the supremum (§3.3);
the true miss rates are at most these, and the one cell at 5.03% is that underestimate. With the
implemented search and a 1,000-point grid in the cells, every cell is at or below its nominal
level (§7).

SCAS keeps 27 one-sided cells over the band, at about 2.5–10 expected conversions in the smaller
arm. The exact interval has none and stays at or below the nominal level.

## 2. Hypothesis

An interval that inverts two one-sided exact unconditional tests, each at α/2, misses on either
side with probability at most α/2 at every value of the parameter and of the nuisance rate. That
is the calibration claim of every interval cell, so all 96 expected failures pass, and no cell
falls short in the other direction beyond the conservatism of a discrete test.

## 3. Method

Arm 1 is the challenger (x₁ of n₁), arm 2 the control (x₂ of n₂); θ is p₁ − p₂ or p₁ / p₂.

### 3.1 Ordering statistic

For a hypothesised θ every table (x₁, x₂) gets the Miettinen–Nurminen score

  T_θ(x₁, x₂) = S(θ) / Ṽ(θ)^½,

with S and Ṽ as in Laud (2017), Appendix A.1 (difference: S = p̂₁ − p̂₂ − θ) and A.2 (ratio:
S = p̂₁ − θp̂₂), the restricted estimates p̃₁, p̃₂ from the closed forms there, and without the
skewness term. This is the statistic of Agresti & Min (2001, §5, the Chan–Zhang interval) and of
Hawila & Berg (2021, eq. 9). N/(N − 1) scales every table's Ṽ alike at a given θ and does not
change the ordering. Tables with Ṽ = 0 get T = 0.

Hawila & Berg's boundary result (their eq. 3–4: the supremum over the composite null lies on the
line p₁ − p₂ = θ) needs the statistic to rise with x₁ and fall with x₂ (Barnard's conditions).
The uncorrected score meets both at every table checked (seven designs up to 1,000 : 1,000, 99
values of the difference in (−1, 1), 101 ratios on e^[−5, 5]). Laud's corrected score does not:
at 100 : 400 it fails at thousands of tables for |θ| near 1 and at single tables from |θ| = 0.02,
because the skewness term is not monotone in the counts (decision 2).

### 3.2 Tails

  P_U(θ) = sup over q of Pr_{θ,q}[T_θ(X₁, X₂) ≥ T_θ(x₁, x₂)],
  P_L(θ) = sup over q of Pr_{θ,q}[T_θ(X₁, X₂) ≤ T_θ(x₁, x₂)],

with q = p₂ the nuisance rate on the line where the parameter equals θ: q ∈ [max(0, −θ),
min(1, 1 − θ)] for the difference (p₁ = q + θ) and q ∈ [0, min(1, 1/θ)] for the ratio (p₁ = θq).
Ties count on the observed table's side (≥ and ≤). For a given q, the probability is
Σ over tables in the region of Bin(x₁; n₁, p₁) · Bin(x₂; n₂, q): one matrix product over all q at
once.

Two-sided interval: the θ with P_U(θ) > α/2 and P_L(θ) > α/2 (Agresti & Min eq. 1). One-sided:
"greater" gives the lower bound from P_U(θ) > α, upper bound +∞ (+∞ for the ratio); "less" the
mirror. Coverage holds at every (θ, q): the interval misses above only where P_U(θ_true) ≤ α/2,
and by the supremum Pr_{θ_true,q}[P_U ≤ α/2] ≤ α/2 (Hawila & Berg, Theorem 1). This needs every
accepted θ inside the interval; §3.4 says how far the search achieves that.

### 3.3 Supremum over the nuisance rate

The probability as a function of q has narrow peaks, and the largest is often at an end of the
range (one arm at rate 0 or 1, allowed once θ ≠ 0). On a 100-point grid without the ends the
supremum fell short of a 3,000-point grid by up to 52%; with the ends, by up to 4% at control
20 and 50, but still up to 35% at 100 : 400, as the peaks narrow with n.

Method: a 100-point grid over the closed range, then a bounded scalar search (`minimize_scalar`,
bounded, to 10⁻⁴ of a grid step) over the two grid intervals around every grid local maximum above
10% of the best. Against a 20,000-point grid at 100 : 400, 400 : 100, 200 : 50 and 20 : 80
(random tables and θ, suprema between 10⁻⁴ and 0.5), the search was never below the dense grid
and at most 3·10⁻⁷ (relative) above it (it finds peaks between grid points). The engine's own test is not affected: scipy's Boschloo p-values at 32 and 512 sampling points
agree on 18 checks (6 tables at 20–500 visitors, three alternatives).

### 3.4 Limits

For a table the accepted set is not always one interval: next to a limit the tails can dip below
α/2 and come back (at 50 : 50, 362 of 2,601 tables for the difference over steps of 0.005; the
count does not change between 100 and 1,000 nuisance points, so these are real). Agresti & Min
(§5) report the same and take the interval from the lowest lower bound to the highest upper bound.
FOE does the same: each limit is the outermost θ where its tail exceeds the level.

**Search.** On θ for the difference, on log θ for the ratio. A scan unit is twice the distance
between the skewness-corrected score limits at z and at z/2 at the same level: about the distance
from the estimate to the limit, and finite when a count is zero (the log-ratio estimate is then
infinite). From the score limit, fixed steps of one unit bracket a crossing, which is bisected to
10⁻⁷; then the points of one unit beyond it are scanned at a step of 0.005 unit, and if any is
accepted, the crossing beyond the outermost one is bisected and scanned again. Doubling steps are
not used, as they can jump over an island.

**Window.** On tables drawn uniformly over the table space (20 : 80, 100 : 400, 400 : 100 and
1,000 : 1,000 visitors, both measures, 1,330 limits), islands reached at most 0.76 unit beyond the
first crossing (99th percentile 0.06–0.53 unit by design and measure), and no scan ended on an
accepted point. On realistic tables (base rates 1–20%, lifts 0–30%) the reach was at most 0.17
unit. A window of one unit covers every measured reach.

**Step.** Some islands are slivers, 0.3–0.6% of a unit wide (at 400 : 100, table 375 / 84, the
ratio's lower limit has accepted islands [0.00625, 0.00646] and [0.01657, 0.01700] on log θ). A
scan steps over an island narrower than its step, and then the interval is slightly short of the
hull, so a tail can miss an accepted value. Computing the engine's two-sided intervals for every
table of 50 : 12 and 20 : 80 visitors, the largest miss rate of a tail over all parameter values
and nuisance rates (the same check as the calibration claim, at every point instead of the grid's):

| Limit search | 50 : 12, difference | 50 : 12, ratio | 20 : 80, difference | 20 : 80, ratio |
|---|---|---|---|---|
| Innermost crossing, no scan | 2.57% | 2.55% | 2.60% | 2.56% |
| Scan step 0.02 unit | 2.55% | 2.55% | 2.60% | 2.50% |
| Scan step 0.005 unit (implemented) | 2.52% | 2.50% | 2.50% | 2.50% |

against a nominal 2.5%. At 20 : 80 with the 0.02 step the whole excess came from skipped islands:
the accepted set's miss rate at that point was 2.37%, the interval's 2.60%. With the 0.005 step
the excess is at most 0.02 percentage points. 9% of the limits of 720 realistic tables moved
between steps 0.02 and 0.002, by up to 7% of the interval's width, most under 2%.

**An exact island search** would remove this. For a fixed region the tail falls as θ moves
outward: moving θ outward makes every pair of rates on the line stochastically smaller in the
direction of the region (difference: for θ′ < θ and any (p₁′, p₂′) with p₁′ − p₂′ = θ′ there is a
pair on the θ line with p₁ ≥ p₁′ and p₂ ≤ p₂′, inside [0, 1] since θ ≤ 1; ratio: p₂ = p₂′,
p₁ = θp₂′, or p₁ = 1, p₂ = 1/θ when θp₂′ > 1). So islands can only start where the region changes,
and a scan point whose region is contained in that of an evaluated, rejected point further in is
rejected too. The scan uses this to skip tails (identical limits on 100 random tables with and
without it); for the difference it skips almost every scan point. For the ratio at larger arms the
region's boundary rotates rather than shrinks (at 1,000 : 1,000 it gains tables at large x₁ at
every step), so most points still need a tail, and a union bound over the added tables (each at
its largest possible probability) is too loose to help. That is why the scan cannot simply be made
fine enough to find every island; an exact search is left for later (decision 4).

### 3.5 Agreement with Boschloo's test

The interval inverts the exact score test, not Boschloo's test: Fisher's statistic, on which
Boschloo's test orders the tables, is defined at equal rates only and does not extend to a family
of tests over θ. So the interval and `is_significant` can disagree. At lift 0, the share of
outcomes where Boschloo's two-sided test and "the two-sided interval excludes the null" disagree:

| Interval | Max over cells | Mean |
|---|---|---|
| `ci_diff`, Newcombe (today) | 2.30% | 0.76% |
| `ci_diff`, exact | 2.16% | 0.86% |
| `ci_relative`, MOVER (today) | 3.38% | 1.19% |
| `ci_relative`, exact | 2.20% | 0.78% |

The exact interval does not make the disagreement smaller on average; the test stays (decision 5).

## 4. Edge cases

- **An arm with no conversions.** Both intervals are defined: `ci_relative` has lower limit −100%
  when the challenger has none, and upper limit +∞ when the control has none. Today MOVER returns
  `None` there and the engine raises `relative_interval_undefined` when the control has
  conversions; that flag no longer occurs in this engine.
- **Both arms at 0% or 100%.** The interval is what the inversion gives (wide); no special case.
- **One-sided.** The open side is ±∞ as now (−∞ / +∞ for `ci_diff`, +∞ for `ci_relative` above).
- **Several challengers.** Each interval at the Šidák α, as now.

## 5. Evidence

Beyond §1.2 and §3:

**Reference values.** The prototype reproduces Agresti & Min's Table 3 (Chan–Zhang column, 95%,
n₁ = n₂ = 10, 11 tables) to within one step of the θ grid used (0.001), e.g. (5, 0): 0.119 / 0.812
against 0.118 / 0.813 (the grid limit lies inside the exact one).

**Width.** Mean two-sided width of `ci_diff`, over base rates and lifts:

| Control : challenger | Newcombe | SCAS | Exact |
|---|---|---|---|
| 20 : 5 | 0.647 | 0.667 | 0.761 (+18%) |
| 20 : 20 | 0.402 | 0.389 | 0.437 (+9%) |
| 20 : 80 | 0.292 | 0.281 | 0.322 (+10%) |
| 50 : 12 | 0.395 | 0.386 | 0.445 (+13%) |
| 50 : 50 | 0.228 | 0.220 | 0.235 (+3%) |
| 50 : 200 | 0.169 | 0.163 | 0.181 (+7%) |
| 100 : 25 | 0.258 | 0.249 | 0.282 (+9%) |
| 100 : 100 | 0.151 | 0.147 | 0.153 (+1%) |
| 100 : 400 | 0.114 | 0.111 | 0.120 (+5%) |

The exact interval is the widest, most with a small arm, as Agresti & Min and Fagerland et al.
describe the tail method (conservative where the test is most discrete). A single two-sided
inversion (Agresti & Min) is shorter but bounds only the sum of the tails, not each tail, so it
does not meet the per-tail claim of the calibration cells or give one-sided bounds (decision 1).

**Runtime** (implemented search, one challenger, both intervals two-sided): 0.4 s at 5 : 20,
0.9 s at 20 : 80, 3.5 s at 100 : 400, 3.1 s at 400 : 100, 5–20 s at 1,000 : 1,000 (most of it the
ratio's scan), against
0.27 s and 19 s for Boschloo's test at 100 : 400 and 1,000 : 1,000 (decision 6). A tail costs a
binary search per x₁ for the region (the score rises with x₁ and falls with x₂, so the region is a
staircase; checked against all tables at 1,600 regions) and binomial sums over the nuisance grid:
8 ms at 100 : 400, 25 ms at 1,000 : 1,000. With a scan step of 0.02 unit and no skipping the
intervals took 1.4 s and 6 s; most of the time is the scan.

## 6. Output changes

- `ci_diff`, `ci_relative`: the intervals of §3, at the same α and alternative.
- `ci_relative_method` and `ci_method`: `"exact_unconditional_score"` (new value of the existing
  string fields; `ci_method` was `"newcombe_hybrid_score"`).
- `ci_relative` defined when an arm has no conversions (§4); `relative_interval_undefined` no
  longer raised by this engine.
- Module docstring: the interval is the exact unconditional score interval (tail method); it can
  disagree with Boschloo's test (§3.5).
- Unchanged: `p_value`, `is_significant` (Boschloo), `BoschlooEngine.newcombe_interval` (public
  method, no longer used by `run`), `compute_newcombe_interval`, `compute_mover_relative_interval`.
- New private module `foe/stats/exact_unconditional.py` (tails, supremum, limit search) and
  `foe.frequentist.confidence.compute_exact_intervals` (not exported); no new public name, no new
  dependency. Model field descriptions and the schema snapshot follow.
- Changelog: a `fixed` fragment.

## 7. Validation

- **Unit tests** (`tests/test_exact_unconditional.py`): Agresti & Min's Table 3 (all 11 tables to
  three decimals); the staircase region against all tables; the supremum against a 5,000-point
  grid; the tail at each returned limit above the level and at most the level 3·10⁻⁷ outside;
  one-sided bounds equal the two-sided limits at 2α; swapping arms mirrors the difference and
  inverts the ratio; zero counts; the engine for each alternative.
- **Calibration** (`tests/calibration/test_boschloo_exact.py`, calibration note §7.5): each
  table's exact p-values at the true value on a closed 1,000-point grid (never above the engine's
  supremum by more than 10⁻¹⁴), a check that the cells count a miss wherever the engine's interval
  excludes a truth, and 36 cells on the engine's own intervals for every table of 20 : 5.
  `SMALL_COUNTS_INTERVALS` (96 entries) and the `ci_relative_undefined` reference row are gone.
  823 tests pass in about 1½ minutes; two-sided tails at most 2.49%, one-sided at most 4.90%, the
  engine's own intervals at most 2.39%.
- **R, notebook 16 (base R):** restricted estimates by bisection on the likelihood, every table's
  score, the supremum on a 400-point grid refined by `optimize`; at every finite limit of 10 tables
  (zero counts, 1 : 4 and 4 : 1, both measures, three alternatives) R's tail is above the level just
  inside and at most the level 10⁻⁶ outside, and FOE's tail equals R's to 10⁻⁶ (largest difference
  6·10⁻¹³); Table 3; the engine with three challengers. 288 checks, about 75 s. Notebook 11
  recomputes the calibration tail rates (to 10⁻⁹); notebook 08 now checks MOVER through its
  primitive.

## 8. Sources

| Source | Used for | Access | Tier |
|---|---|---|---|
| Agresti & Min (2001), *On small-sample confidence intervals for parameters in discrete distributions*, Biometrics 57(3):963–971 | Tail method, eq. (1); the Chan–Zhang score statistic and the unconditional supremum (§5); disjoint accepted sets and the hull (§5); the ratio by the same construction (§6); Table 3; Berger–Boos gives no gain (§5) | Open: journal reprint on the first author's site (alanagresti.com) | 1 |
| Hawila & Berg (2021), *Exact-corrected confidence interval for risk difference in noninferiority binomial trials*, arXiv:2104.04660v3 | Exact unconditional p-value (eq. 2, 4); Barnard's conditions (eq. 3) and the boundary supremum; validity (Theorem 1); the Chan–Zhang interval (§2.3); the δ-projected score (eq. 9) | Open: arXiv | 1 |
| Laud (2017), Pharmaceutical Statistics 16(5):334–348 | S, Ṽ and the restricted estimates (A.1, A.2), already in `foe.stats.score` | Open: White Rose eprint 116496 | 1 |
| Chan & Zhang (1999), Biometrics 55(4):1202–1209 | The method's origin | Paywalled; not checked | Attribution only |
| Fagerland, Lydersen & Laake, *Recommended confidence intervals for two independent binomial proportions*, Statistical Methods in Medical Research | Not relied on: the copy found is a publisher's proof on a course page, not an author's copy | — | Not used |

## 9. Decisions

1. **Interval.** The tail method (two one-sided exact unconditional tests at α/2; one-sided bound
   at α) for `ci_diff` and `ci_relative`. Alternatives: SCAS, as `run_synthesis` (27 one-sided
   cells over the band, up to 8.16%); a single two-sided inversion (Agresti & Min), shorter but
   with no bound per tail and no one-sided form.
2. **Ordering statistic.** The Miettinen–Nurminen score without skewness correction, as published;
   it meets Barnard's conditions. Alternative: Laud's corrected score, the statistic of
   `run_synthesis`, which breaks them with unequal arms.
3. **Supremum.** Closed nuisance range, 100-point grid and a bounded search around each grid
   maximum (§3.3). Alternative: Berger–Boos restriction to a confidence set for the nuisance rate,
   faster, but it changes the p-value and gives no gain in coverage or width (Agresti & Min §5).
4. **Limits.** The hull of the accepted set (§3.4), as Agresti & Min: bisection from the score
   limit and a scan of one unit beyond each crossing at a step of 0.005 unit. Islands narrower
   than the step can be skipped, so a tail's miss rate is at most α/2 up to such islands (largest
   measured 2.52% against 2.5%); the docstrings say so. Alternatives: a step of 0.02 unit, three
   times faster, up to 2.60%; the innermost crossing, no scan, up to 2.60%; an exact island
   search (§3.4), open-ended research, left as possible future work.
5. **Test.** Boschloo's test unchanged; the interval may disagree with it (§3.5), documented in the
   docstring and kept as a reference row. Alternative: replace the test with the exact score test
   at θ = 0, which agrees with the interval by construction but is no longer Boschloo's test (a
   separate item).
6. **Runtime.** About 4 s a challenger at 100 : 400 and 15–20 s at 1,000 : 1,000 for both
   intervals, roughly doubling the engine's time at the cap and adding seconds at small sizes;
   `max_visitors_per_arm` stays 1,000. Alternatives: lower the cap (a behaviour change for callers
   between the new and old cap), or decision 3's Berger–Boos restriction.
7. **Zero counts.** `ci_relative` reported when an arm has no conversions (§4); the
   `relative_interval_undefined` flag no longer comes from this engine.
8. **Release.** A `fixed` fragment in the next minor release, as the new value of
   `ci_relative_method` is an addition (`docs/stability.md`).
