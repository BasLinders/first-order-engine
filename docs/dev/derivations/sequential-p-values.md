# Sequential p-values and confidence intervals (roadmap item C1.17)

Status: **implemented 2026-12-23**; decisions in §10. Settled during implementation: the search
for the repeated p-value starts at the look's nominal p-value, which the repeated p-value never
undercuts, so 56 looks take 0.34 s rather than 2.2 s; a p-value found by the search within its
tolerance of the level is moved to the side of the level the test's status gives, so the two
always agree; the restricted rates and the score for the difference got vectorised forms
(`foe/stats/score.py`), equal to the scalar ones, for the interval searches and the calibration.
Calibration: the always-valid p-value at most 0.0007, 0.0043, 0.046 and 0.099 at levels 0.001,
0.01, 0.1 and 0.2, its interval's non-coverage at most 0.021 (72 cells); the repeated p-value at
most 0.00045, 0.0045, 0.079 and 0.144, the repeated interval's non-coverage at most 0.053 (96
cells, 1.9 standard errors above 0.05); `test_gsd` now takes about 6 minutes. The R oracle
(notebooks 06 and 09, 309 and 227 checks) integrates the mixture likelihood ratio and inverts it
by root finding; its boundary recursion leaves out looks whose spent increment is below 1e-15,
whose boundary is infinite (exact, by independent increments), and searches the repeated p-value
from 1e-5 up, because its half-line quadrature drifts at levels near 1e-10.

The mixture sequential test (mSPRT, `SequentialEngine`) reports its log mixture likelihood ratio
(LLR) against a boundary, and the group-sequential test (`GSDEngine`) its z-score against a
boundary. Neither reports a p-value or a confidence interval. A caller who wants one computes the
fixed-horizon p-value or interval of the counts so far. After repeated looks that is wrong: it is
the number the sequential designs exist to replace. The recommendation (A2,
[recommendation](../design/recommendation.md) §10, decision 7) can therefore cite only the LLR or
the z-score as evidence.

This note defines what each design can report while keeping its guarantee:

- the mSPRT's always-valid p-value and always-valid confidence interval;
- the group-sequential test's repeated p-value and repeated confidence interval.

It measures all four under repeated looks and sets out their cost.

## 1. What sequential inference must do

A p-value process (p_k) over looks k = 1, 2, … is valid under repeated looks when, for any rule
the caller uses to decide when to stop (a stopping time T),

  P₀(p_T ≤ s) ≤ s for every s in [0, 1].

This is Johari, Pekelis & Walsh's Definition 1, eq. (3). A confidence interval process (CI_k) is
valid when P_θ(θ ∈ CI_T) ≥ 1 − α for every θ (their Definition 2, eq. (6)). The group-sequential
form is simultaneous coverage, P_θ(θ ∈ CI_k for all k) ≥ 1 − α (§3).

The fixed-horizon versions fail this. Under the null, with a base rate of 0.05, 2,000 visitors a
day in each arm and 20,000 experiments, checking the two-proportion z-test at every daily look
finds p ≤ 0.05 at some look in:

- 22% of experiments over 14 days;
- 33% over 56 days.

The mSPRT calibration module records the same in its reference rows `peeking_fixed_horizon_z`.

The p-values and intervals below are built so that p_k ≤ α, and the interval excluding 0, hold
exactly when the design's boundary has been crossed at level α. They add no new decision. They
put the existing one on the p-value scale at every level, and on the scale of the effect.

## 2. The mSPRT

### 2.1 Always-valid p-value

**Definition.** Johari, Pekelis & Walsh's Theorem 1, part 1, takes a family of sequential tests
(T(α), δ(α)) nested in α. Then

  p_n = inf{α : T(α) ≤ n, δ(α) = 1}

is an always-valid p-value process. For the mSPRT, T(α) is the first n where the mixture
likelihood ratio Λ_n reaches 1/α (eq. (8)), with Λ_n as in eq. (7). The test at level α has
stopped by look n exactly when max_{j≤n} Λ_j ≥ 1/α. So

  p_n = min(1, min_{j≤n} 1/Λ_j) = min(1, exp(−max_{j≤n} LLR_j)).

This is the running minimum, so it never rises. Its value at look n is the smallest level at which
the test would already have stopped.

**Status agreement.** The engine's upper boundary is log(m/α) for m challengers (Bonferroni). So
p_n ≤ α/m exactly when some look up to n has LLR ≥ log(m/α), up to rounding. That is the first
crossing the recommendation reads (`winner` or `significant_loss`).

**Multiplicity.** Bonferroni commutes with always validity (Johari, Pekelis & Walsh §7.3,
Proposition 7 in their appendix C). So comparing each challenger's p_n with α/m keeps the
family-wise error at α whenever the caller stops.

**Approximation.** For conversion data the engine plugs the pooled variance into the normal mixture
likelihood ratio. Johari, Pekelis & Walsh §6.1 justify this by the central limit theorem, so the
guarantee is approximate. §5.1 measures it.

**Futility.** The lower boundary log(β) is a non-binding stop. Stopping there can only lower the
chance of a rejection, so the p-value stays valid.

### 2.2 Always-valid confidence interval

**Definition.** Johari, Pekelis & Walsh's Proposition 1: if (p_n^θ) is an always-valid p-value
process for the test of each θ, then

  CI_n = {θ : p_n^θ > α}

is an always-valid (1 − α) interval process. With the running-minimum p-value of §2.1 at each θ,
this is the running intersection CI_n = ∩_{j≤n} {θ : LLR_j(θ) < log(m/α)}.

**The LLR at θ.** For the difference θ = p_v − p_c, LLR_n(θ) is the engine's statistic with the
difference shifted by θ. The variance is taken at the restricted maximum-likelihood rates under
p_v − p_c = θ:

  V(θ) = p̃_v(1 − p̃_v)/n_v + p̃_c(1 − p̃_c)/n_c,
  LLR(θ) = ½ [log(V/(V + τ)) + (Δ̂ − θ)²/V · τ/(V + τ)].

The rates come from Miettinen & Nurminen's cubic in the closed form of Laud (2017), Appendix A.1,
already in `foe.stats.score`. At θ = 0 the restricted rates are the pooled rate, so LLR(0) is the
engine's LLR exactly (checked: 0.711239225893077 both ways). The interval therefore excludes 0
exactly when the test has crossed. A one-sample test uses V(θ) = (b + θ)(1 − b − θ)/n for
baseline b, which at θ = 0 is the engine's variance.

**Shape.** LLR(θ) is not minimised exactly at Δ̂, because V(θ) moves with θ. In 600 random sides
(rates 0.01–0.5, 20–20,000 visitors an arm, two values of τ), it fell or rose monotonically
everywhere it was above 0. The 13 exceptions all lay next to the minimum, at LLR below 0. The
boundary log(m/α) is above 0, so each look's set {LLR < log(m/α)} is an interval around Δ̂. Its
ends are found by bisection outward from Δ̂, every look of a trajectory at once, to a bracket of
width 10⁻¹⁴. The bracket's inner end is reported, so the interval stays inside {LLR < log(m/α)}.

**Empty intersection.** The running intersection is empty only when every θ was excluded at some
look. Under the model that has probability at most α/m, and it signals an effect that changed
during the test. The engine then reports the latest look's own interval, which is also always
valid (decision 9).

### 2.3 Worked example

1,000 visitors a day in each arm, τ = 0.005², one challenger, α = 0.05:

| Day | Control conv. | Challenger conv. | LLR | Always-valid p | Always-valid 95% CI (difference) |
|---|---|---|---|---|---|
| 1 | 50 | 58 | −0.048 | 1 | (−0.060, 0.079) |
| 2 | 98 | 117 | 0.092 | 0.912 | (−0.023, 0.043) |
| 3 | 151 | 180 | 0.292 | 0.747 | (−0.014, 0.034) |
| 4 | 199 | 236 | 0.481 | 0.618 | (−0.010, 0.028) |
| 5 | 252 | 288 | 0.298 | 0.618 | (−0.009, 0.023) |
| 6 | 300 | 349 | 0.711 | 0.491 | (−0.006, 0.022) |

On day 6 the fixed-horizon test gives p ≈ 0.048 and the 95% score interval (0.0001, 0.016). The
always-valid numbers are wider because they pay for every look the caller could have taken.

## 3. The group-sequential test

### 3.1 Repeated p-value

**Definition.** Take an error-spending design with boundaries c_k(α) at level α. The repeated
p-value at look k is the smallest level at which that look rejects:

  P_k = inf{α : |Z_k| ≥ c_k(α)}

for a two-sided test, with Z_k (or −Z_k) for a one-sided one. Here c_k(α) is the boundary of the
same design (the same looks, information and spending function) run at level α. The definition is
that of Jennison & Turnbull (2000), as stated in two open sources:

- Zhao et al. (2023), eq. (1);
- Kluge & Brannath (2026), §2, who write it as sup{α : p_k > α_k(α)}, with p_k the nominal p-value
  and α_k(α) the nominal level of look k.

The two forms agree when c_k(α) decreases and is continuous in α.

**Validity.** If c_k(α) decreases and is continuous in α, then {P_k ≤ s} = {|Z_k| ≥ c_k(s)} for
each look. Hence

  P₀(P_k ≤ s for some k) = P₀(the level-s design crosses at some look) = s

in the normal limit. Kluge & Brannath assume no binding futility stop, and `GSDEngine` has none.

**Monotonicity checked.** The engine's boundary recursion
(`foe.stats.group_sequential.ErrorSpendingBoundary`) never increases with α. This was checked on
80 levels from 10⁻¹⁰ to 1 (to 0.5 one-sided), with ten unequally spaced looks, O'Brien–Fleming-type
and Pocock-type spending, one- and two-sided.

**Status agreement.** The engine tests each challenger at the Šidák level 1 − (1 − α)^(1/m), and
P_k is computed for that per-comparison design. So P_k ≤ that level exactly when look k is
`significant`, up to the root tolerance (decision 4).

**No closed form.** c_k(α) depends on the boundaries of every earlier look at the same α. So P_k is
a root in α, and each evaluation reruns the boundary recursion over looks 1, …, k at a trial α.
Brent's method on log α needs 5–7 evaluations (§5.3).

### 3.2 Repeated confidence interval

**Definition.** Invert the group-sequential test at each look:

  RCI_k = {θ : |Z_k(θ)| < c_k(α)},

where Z_k(θ) is the test statistic for H0: effect = θ (Robertson et al. 2024, §3.2). The sequence
has simultaneous coverage, P_θ(θ ∈ RCI_k for all k) = 1 − α in the normal limit (Robertson et al.
§4.2.1; Holmes & Walker 2026, supplement §S12, with the boundaries c_k built by the same
recursion). So the interval at the look where the caller stops covers with probability at least
1 − α, whatever the reason for stopping.

**The statistic.** `GSDEngine` tests with the skewness-corrected score at θ = 0 (Laud 2017,
eq. (3), Appendix A.1). `foe.stats.score` already inverts that score for the rate difference
(`score_interval_difference`) and the rate ratio (`score_interval_ratio`), and both equal the
engine's statistic at the null value. So RCI_k at the per-comparison boundary c_k is:

- `score_interval_difference(…, z = c_k)` for the difference;
- `score_interval_ratio(…, z = c_k)` − 1 for the relative lift.

Each excludes the null value exactly when look k is `significant`: 0 of 2,000 random looks
disagreed (rates 0.02–0.4, 50–20,000 visitors an arm, c from 1.8 to 4.5). A one-sample test uses
the single-rate score limit of C8.1 (`rate_score_limit`), shifted by the baseline. A one-sided test
gives one bound: the lower bound for "greater", the upper bound for "less".

**Cost.** Two root searches per look and scale take 0.007 s for 56 looks, difference and ratio
together. So every look gets its interval.

### 3.3 Worked example

Four equally spaced looks, two-sided, α = 0.05, z = 1.2, 1.9, 2.3, 2.1:

| Look | z | Nominal p | Boundary, O'Brien–Fleming-type | Repeated p | Boundary, Pocock-type | Repeated p |
|---|---|---|---|---|---|---|
| 1 | 1.2 | 0.230 | 4.333 | 0.862 | 2.368 | 0.644 |
| 2 | 1.9 | 0.057 | 2.963 | 0.247 | 2.368 | 0.147 |
| 3 | 2.3 | 0.021 | 2.359 | 0.057 | 2.358 | 0.058 |
| 4 | 2.1 | 0.036 | 2.014 | 0.040 | 2.350 | 0.087 |

The repeated p-value falls below 0.05 exactly where z crosses the boundary: look 4 under
O'Brien–Fleming-type spending, and no look under Pocock-type spending.

The repeated intervals use the O'Brien–Fleming-type boundaries above. Each look adds 2,500
visitors an arm. The control converts 125, 250, 375 and 500; the challenger 140, 290, 430 and
560:

| Look | Score z | Repeated 95% CI (difference) | Fixed-horizon 95% CI |
|---|---|---|---|
| 1 | 0.947 | (−0.0219, 0.0341) | (−0.0065, 0.0185) |
| 2 | 1.770 | (−0.0054, 0.0215) | (−0.0009, 0.0169) |
| 3 | 1.993 | (−0.0014, 0.0160) | (0.0001, 0.0146) |
| 4 | 1.894 | (−0.0004, 0.0124) | (−0.0002, 0.0122) |

At look 3 the fixed-horizon interval excludes 0 but the repeated one does not. By the last look the
two nearly agree, as the O'Brien–Fleming-type boundary approaches the fixed-horizon critical value.

## 4. Edge cases

- **Before any alpha is spent** (c_k = ∞, or c_k(1) > |Z_k|): P_k = 1, and the repeated interval
  is the whole range. That is (−1, 1) for the difference, and (−1, ∞) for the relative lift.
- **One-sided group-sequential tests.** The recursion keeps boundaries at or above 0, so the search
  stops at α = 0.5. Above it, P_k is reported as 1 (decision 4). This is conservative, and the
  decision is unchanged at any α ≤ 0.5.
- **Very small p.** The search starts at 10⁻¹⁵. A smaller root is reported as 10⁻¹⁵, which is
  conservative.
- **Rows that are not new looks** (information grown by less than 0.1%), and rows after the test
  stopped, repeat the last look's values, as the boundary and status do today.
- **mSPRT rows where an arm is empty** have LLR 0: the p-value carries the last value, and the
  interval is the whole range intersected with the earlier ones.
- **No variance** (every visitor converted, or none, in both arms) is handled per statistic:
  - the mSPRT LLR is 0 at θ = 0, so the p-value carries the last value;
  - at other θ the restricted variance is positive, so the interval is still defined;
  - the score intervals handle it as they do today.
- **Directional claims.** Both tests are two-sided by default. The p-value is for "no difference",
  and the interval gives the direction and size.

## 5. Evidence

### 5.1 mSPRT: validity at several levels

**p-value.** The prototype ran on the mSPRT calibration grid, 144 two-sample cells of 20,000 null
trajectories each:

- base rates 0.01, 0.05 and 0.20;
- 20, 200 and 2,000 control visitors a day;
- 14 and 56 days;
- MDE 10% and 30% of the base rate (τ = MDE²);
- 50/50 and 20/80 splits;
- one and three challengers.

The table shows the share of trajectories whose Bonferroni-adjusted always-valid p-value,
min(1, m · p_n), fell to s or below at some look:

| Level s | 0.001 | 0.01 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|
| Largest share over the 144 cells | 0.0005 | 0.0042 | 0.0232 | 0.0462 | 0.0957 |

No cell exceeds its level; the closest is 2.2 standard errors below it. Run time: 28 s.

**Interval.** 64 cells of 2,000 trajectories:

- base rates 0.05 and 0.20;
- 200 and 2,000 visitors a day;
- 14 and 56 days;
- MDE 10% and 30%;
- true relative lift 0 and 20%;
- 50/50 and 20/80 splits;
- α = 0.05.

The table shows the share whose running interval ever excluded the true difference:

| | Largest share over the 64 cells |
|---|---|
| True difference excluded at some look | 0.0255 |

Both are conservative, as the mSPRT is: the boundary overshoots between looks, and the plug-in
variance did not push any cell above its level. Run time: 22 s.

### 5.2 Group-sequential: validity at several levels

**p-value.** The prototype ran 64 cells of 20,000 binomial null paths, with the skewness-corrected
score as in the engine:

- base rates 0.05 and 0.20;
- 200 and 2,000 control visitors a day;
- 14 and 28 daily looks;
- 50/50 and 20/80 splits;
- O'Brien–Fleming-type and Pocock-type spending;
- one- and two-sided.

The p-value is the one decision 3 reports: at the first look that crosses at α = 0.05, or else at
the last look. {P ≤ s} was evaluated as the crossing of the level-s boundary at that look (§3.1).

| Level s | 0.001 | 0.01 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|
| Smallest share with P ≤ s | 0 | 0 | 0.0442 | 0.0538 | 0.0847 |
| Largest share with P ≤ s | 0.0003 | 0.0036 | 0.0537 | 0.0775 | 0.1394 |

No cell exceeds its level by more than 2.4 standard errors (0.0537 at s = 0.05, the false-positive
rate the existing calibration module measures). Run time: 15 s.

- Below α the shares are near 0: the test stops at its first crossing, where P is just below α.
- Above α the p-value is conservative, because a path that never crossed is read at its last look
  only.

**Interval.** 96 cells of 2,000 paths, two-sided, up to the look where the test stopped:

- base rates 0.05 and 0.20;
- 200 and 2,000 visitors a day;
- 14 and 28 looks;
- true relative lift 0, 10% and 30%;
- 50/50 and 20/80 splits;
- both spending functions.

The share whose repeated interval ever excluded the true difference was between 0 and 0.059. No
cell was more than 1.9 standard errors above 0.05. Under a true effect the share is near 0,
because the test stops early and the interval is read only up to then. Run time: 10 s.

### 5.3 Cost of the repeated p-value

The boundary recursion over K looks takes 6 ms at K = 14 and 88 ms at K = 56, growing about as K².
Timings for repeated p-values on null and alternative paths, two-sided, eight paths per row,
computing up to the first look with P ≤ 0.05:

| Looks | At every look: median (max) per challenger | Evaluations per look |
|---|---|---|
| 28 | 0.2–0.8 s (1.4 s) | 4.7–7.2 |
| 56 | 1.9–4.2 s (7.4 s) | 4.4–7.2 |

Computing P once, at the look the result rests on (decision 3), takes 5–7 evaluations of one
recursion. That is about 0.5 s per challenger at 56 daily looks, and well under 0.1 s at 14. The
intervals take under 0.01 s for 56 looks in either design.

## 6. Limits

- The mSPRT p-value and interval inherit the plug-in approximation for conversion data (§2.1).
  They were conservative in every cell measured, but no exact guarantee holds at small counts.
- The repeated p-value and interval are valid in the normal limit. With few conversions, the score
  statistic's discreteness moves the rate around the level, as it moves the false-positive rate
  today ([two-proportion skewness](two-proportion-skewness.md), §4–5).
- A repeated p-value at the last look of a path that never crossed is conservative (§5.2). It is
  not the stagewise-ordering p-value or interval of a completed design, which would need the design
  to have been followed exactly.
- The mSPRT interval is for the difference only. Its mixture is on the difference, and a ratio form
  would need its own mixture.

## 7. Output

All new fields are optional in the schema (decision 8).

**`SequentialLook`, per look:**

- `always_valid_p_value`: p_n of §2.1, unadjusted;
- `ci_diff_low`, `ci_diff_high`: the always-valid interval of §2.2 for the difference (challenger
  minus control, or minus `baseline_cr`), at level 1 − α/m.

**`GroupSequentialLook`, per look:**

- `ci_diff_low`, `ci_diff_high`, `ci_relative_low`, `ci_relative_high`: the repeated interval of
  §3.2 at the look's per-comparison boundary;
- a one-sided test has one bound and the open end of its range.

**`GroupSequentialTrajectory`:**

- `repeated_p_value`: P of §3.1 at the stopping look, or else at the last look evaluated.

**Comparing with the level.** Compare each p-value with `analysis_settings.alpha_per_comparison`:
α/m for the mSPRT, the Šidák level for the group-sequential test.

**`EvidenceKind`** gains `always_valid_p_value` and `repeated_p_value`. The recommendation cites
them next to the LLR and z-score, with `alpha_per_comparison` as the threshold, and cites the
interval's ends as it does for fixed tests (`diff_ci_low`, `diff_ci_high`, `relative_ci_low`). No
action changes: each p-value crosses its threshold, and each interval excludes 0, exactly when the
boundary is crossed.

## 8. Validation

**Unit tests:**

- mSPRT:
  - the p-value is the running minimum of min(1, exp(−LLR)), and p ≤ α/m exactly when a look has
    crossed;
  - the interval at θ = 0 matches the engine's LLR;
  - each look's set is an interval;
  - the running intersection excludes 0 exactly when a look has crossed;
  - the empty-intersection fallback.
- Repeated p-value:
  - it solves c_k(P) = |Z_k| to the root tolerance;
  - P ≤ level exactly when the status is `significant`;
  - P is 1 before alpha is spent;
  - the one-sided cap.
- Repeated interval:
  - it equals the score interval at c_k;
  - it excludes 0 exactly when the look is `significant`;
  - it is the whole range before alpha is spent;
  - one-sided bounds.
- Frozen rows, JSON round trips, `to_arrays`, and the recommendation's evidence.

**Calibration:**

- The mSPRT module gains rows for the always-valid p-value at levels 0.001, 0.01, 0.1 and 0.2, each
  AT_MOST its level, on its two- and one-sample cells (level 0.05 is the existing false-positive
  claim). It also gains rows for the interval's simultaneous non-coverage, AT_MOST α, at a true
  relative lift of 0 and 20%.
- The group-sequential module gains the same rows for the repeated p-value and interval.
- In bulk, all rows use the equivalence with a boundary crossing at the true value. A separate test
  checks the engines' outputs against that equivalence on simulated trajectories.
- Both modules stay within the runtime limit; the interval rows use fewer trajectories where they
  need scalar root searches.

**R oracle:**

- Notebook 06 re-run with:
  - the running minimum of 1/Λ;
  - the always-valid interval found by `uniroot` on R's own LLR at the restricted rates, which R
    solves with `optimize` on the constrained binomial likelihood;
  - in both, R's own numerical integration of the mixture likelihood ratio.
- Notebook 09 re-run with:
  - repeated p-values found by `uniroot` over α on R's own boundaries from nested quadrature, for
    designs of up to four looks (O'Brien–Fleming-type and Pocock-type, one- and two-sided);
  - repeated intervals by `uniroot` on R's own skewness-corrected score;
  - engine trajectories.

## 9. Sources

- **Johari, Pekelis & Walsh**, *Always valid inference: bringing sequential analysis to A/B
  testing*, arXiv:1512.04922 (v3, 2019). Tier 1, open. Used:
  - Definition 1, eq. (3), and Definition 2, eq. (6): always-valid p-values and intervals;
  - Theorem 1, part 1: the p-value of a nested family of sequential tests;
  - Proposition 1: intervals from p-values;
  - eq. (7)–(9): the mixture likelihood ratio and the mSPRT;
  - §6.1: two streams, binary data by the central limit theorem;
  - §7.3 and Proposition 7: Bonferroni commutes with always validity.

  The running-minimum form in §2.1 follows from Theorem 1 with eq. (8); the paper does not number
  it.
- **Jennison & Turnbull (2000)**, *Group sequential methods with applications to clinical trials*,
  for the repeated p-value and repeated confidence interval, and **Jennison & Turnbull (1989)**,
  *Interim analyses: the repeated confidence interval approach*, JRSS B 51(3). Tier 2: neither has
  an open copy. Checked via the open sources below; equation numbers not verified.
  - **Zhao, Liu, Sun & Anderson (2023)**, *Adjusted inference for multiple testing procedure in
    group sequential designs*, arXiv:2311.15498, eq. (1): the repeated p-value as the infimum
    level, and the sequential p-value as the minimum over looks.
  - **Kluge & Brannath (2026)**, *Informative simultaneous confidence intervals in graphical group
    sequential test procedures*, arXiv:2605.12103, §2: the repeated p-value as the supremum over
    nominal levels, citing Posch et al. 2008; nominal levels increasing and continuous in α; no
    binding futility stop.
  - **Robertson et al. (2024)**, *Confidence intervals for adaptive trial designs I: a
    methodological review*, arXiv:2411.08495, §3.2 (RCI_k = {θ₀ : |Z_k(θ₀)| < c_k(α)}) and §4.2.1
    (simultaneous coverage, validity at any stopping time).
  - **Holmes & Walker (2026)**, *Predicting fixed-sample test decisions enables anytime-valid
    inference*, arXiv:2602.13872, supplement §S12: repeated intervals with simultaneous coverage,
    and the boundary recursion P(|T_n| ≥ c_n, |T_j| < c_j for j < n) = α_n.

  The open sources agree with each other.
- **Laud (2017)**, *Equal-tailed confidence intervals for comparison of rates*, and
  **Miettinen & Nurminen (1985)**: the corrected score and the restricted rates, as used and
  checked in C1.9 and C1.10.

## 10. Decisions

Each decision states what was chosen and why; the alternatives follow.

1. **mSPRT p-value: the running minimum**, p_n = min(1, min_{j≤n} exp(−LLR_j)), per look. It is the
   smallest always-valid p-value of the mSPRT (Theorem 1) and agrees with the first crossing the
   recommendation reads. Alternative: the current value min(1, exp(−LLR_n)), also valid, but
   larger, and it can rise again after a crossing.
2. **Multiplicity: unadjusted p-values compared with `alpha_per_comparison`, and intervals at that
   level.** The level is α/m for the mSPRT (Bonferroni) and the Šidák level for the
   group-sequential test. The fixed-horizon tests already report this way. Alternative: adjusted
   p-values, min(1, m · p) and 1 − (1 − P)^m, compared with α.
3. **Repeated p-value: one per challenger**, `GroupSequentialTrajectory.repeated_p_value`, at the
   stopping look or else at the last look evaluated. These are the looks the status and the
   recommendation read, at about 0.5 s per challenger at 56 daily looks (§5.3). Alternatives:
   - a field on every look: up to 7 s per challenger at 56 looks;
   - the sequential p-value (the minimum over looks): it needs every look, and differs from the
     trajectory value only on paths that never crossed.
4. **Search: Brent's method on log α**, from 10⁻¹⁵ up to 1 (two-sided) or 0.5 (one-sided), to a
   relative tolerance of 10⁻⁸. Roots outside that range are reported as 10⁻¹⁵ or 1. Alternative:
   bisection, which needs twice the evaluations.
5. **Recommendation: the new kinds are cited as evidence, with the intervals' ends, and the
   rationale gives the p-value** next to the LLR or z-score. Actions do not change (§7).
   Alternative: evidence only, with the rationale text unchanged.
6. **Scope: p-values and confidence intervals**: the always-valid interval of the mSPRT (§2.2) and
   the repeated interval of the group-sequential test (§3.2). Alternative: p-values only, with the
   intervals as a later roadmap item.
7. **Validation as in §8.** Alternative: gate only level α (today's false-positive claims), with the
   other levels and the intervals as reference rows.
8. **Release:**
   - an `added` fragment in the minor release after stage 3;
   - all new fields optional in the schema, absent in results saved by earlier versions;
   - the A2 note §3 updated when this is implemented.

   Alternative: required fields, which would make saved results from earlier versions fail to load.
9. **mSPRT interval: the LLR inverted at the restricted rates, as a running intersection.** If the
   intersection is empty, the latest look's own interval is reported. The restricted rates make the
   interval exclude 0 exactly when the test crosses (§2.2), and the intersection matches the
   running-minimum p-value (decision 1). Alternatives:
   - the unrestricted variance p̂(1 − p̂)/n per arm: simpler, but at θ = 0 it differs from the
     test's pooled variance, so the interval and the status can disagree;
   - each look's own interval without the intersection: valid, wider, and consistent only with the
     current-value p-value.
10. **Repeated interval: the skewness-corrected score inverted at the look's boundary, for the
    difference and the relative lift, at every look.** It is the engine's own statistic, so it
    agrees with the status. It already exists for fixed-horizon intervals (C1.10), and it costs
    under 0.01 s for 56 looks. Alternative: the Wald form, estimate ± c_k · standard error, which
    can disagree with the score test near the boundary.
