# Ratio metrics with the delta method (roadmap item B1)

Status: **implemented 2026-12-21**; decisions in §10. Settled during implementation:

- **Where it lives:** the primitive (ratio, delta variance from the six sums, the two-arm z test
  with Fieller's interval) in `foe/stats/ratio_metric.py`; the engine route in
  `foe/continuous/ratio.py`; the sums as the model `RatioSums` and the function
  `ContinuousMetricEngine.ratio_test_from_sums`.
- **Control:** two arms need no `control_label` for the p-value (the second label against the
  first, sorted); `mean_comparisons` (method "delta") only with one, as for the lognormal test.
  Three or more arms without `control_label` raise `ValueError`.
- **Zero variance:** when both arms of a comparison have zero variance, z is None and the p-value 1;
  `insufficient_variance` when every arm has zero variance.
- **Output:** `summary_stats` per arm holds the arm (keyed by the group column), `ratio`, `se`,
  `units` and `orders`. The post-hoc rows carry the Bonferroni interval on the difference;
  `mean_comparisons` the unadjusted one.
- **Input hash:** with `unit_col`, a `unit` column: each id's position in the sorted distinct ids
  (as strings), the list excluded. `ratio_test_from_sums` hashes the six sums, one row per arm.
- **Measured** (calibration module `test_ratio_metrics`, 41 cells, about 30 s on 8 processes):
  each tail 1.8–3.0% in 21 null cells (50–5,000 buyers); misses of the 95% intervals 4.4–5.7%
  (difference) and 4.4–5.6% (Fieller) with a 5% lift; the global p-value with three or four arms
  3.4–4.4%; the engine without `unit_col` (reference) 3.5% without a buyer effect and 35.8% with
  σᵤ = 1 and heavy orders at 200 buyers. R notebook 23: 254 checks.

Experiments randomise users (or another unit: a session, a device, an account), but many metrics
are averaged over something smaller: average order value is revenue per *order*, a click-through
rate is clicks per *page view*. A user with several orders contributes several rows, and those rows
are not independent: a user who spends a lot tends to spend a lot on every order. The continuous
engine treats each row as an independent observation, so with repeat buyers its standard errors
are too small and it calls differences significant that are not there.

This note measures how far off the engine is, derives the delta-method test that uses the
randomisation unit (Deng, Knoblich & Lu 2018), and sets out how the engine takes it up.

## 1. What is wrong today

`ContinuousMetricEngine.run_comparison_suite` takes a frame with a metric column and a variant
column. `AnalysisUnit.PER_TRANSACTION` is the default: zero rows are dropped and every remaining row
is an order. Every route (Welch's test, the lognormal test of means, the Gamma test of means, the
rank tests, negative binomial for counts) then treats the orders as independent.

The data extraction (`foe.data`, `build_continuous`) returns one row per user and order, with the
user id (`variant_user_pseudo_id`) and the order id. The engine never receives the user id, so it
cannot see that rows belong together.

Two consequences:

- **Per transaction** (average order value): repeat buyers make rows correlated, and the standard
  errors are too small. §5.1 measures false-positive rates up to 34.5% at a nominal 5%.
- **Per visitor** (revenue per visitor): the export has one row per order for buyers and one row
  for each non-buyer. The mean per row is then not revenue per visitor (a buyer with two orders
  counts as two visitors), and the rows are correlated in the same way. Non-buyers come with an
  empty revenue, which the engine drops unless the caller fills it with 0.

Nothing flags either case.

## 2. Model and estimator

Arm *g* has *K* randomisation units (users). Unit *i* has *Nᵢ* analysis-unit observations (orders)
with values *Yᵢⱼ*, and sum *Sᵢ = Σⱼ Yᵢⱼ*. Units are independent of each other; orders within a unit
need not be. The metric is the ratio of totals

  R = Σᵢ Sᵢ / Σᵢ Nᵢ = S̄ / N̄,

the average order value of the arm, which is a ratio of two means of independent unit-level
quantities. By the delta method (Deng et al. 2018, §3.2, eq. (6)),

  Var(R) ≈ (1 / (K μ_N²)) · (σ_S² − 2 (μ_S/μ_N) σ_SN + (μ_S²/μ_N²) σ_N²),

estimated with the sample moments of (Sᵢ, Nᵢ). Equivalently, with dᵢ = Sᵢ − R Nᵢ,

  v = Σᵢ dᵢ² / ((K − 1) K N̄²),

the variance of a centred unit-level quantity: both the spread of the unit sums and the spread of
the number of orders per unit contribute. Units without orders add dᵢ = 0 and change neither R nor
v (up to K against K − 1), so buyers alone give the same answer as all users. This is also the
cluster-robust (sandwich) standard error of the mean with users as clusters (Deng et al. 2018, §3.3).

Five sums per arm are sufficient: K, ΣSᵢ, ΣNᵢ, ΣSᵢ², ΣNᵢ², ΣSᵢNᵢ (with K, six numbers), so the test
can run on sums computed in SQL.

Two arms, independent: the difference R₁ − R₀ has variance v₁ + v₀, giving a Wald test and
interval. The relative lift R₁/R₀ − 1 has three intervals in common use: the delta method on the
ratio (Deng et al. 2018, eq. (4)), the delta method on the log ratio, and Fieller's interval
(eq. (2); `foe.stats.ratio.fieller_interval`, which FOE already uses for relative lifts since C1.5).

Per visitor, with the unit id the metric is a plain mean of independent unit totals Sᵢ (zero for
non-buyers). No delta method is needed: aggregating the rows to one row per unit makes the
existing per-visitor routes valid as they are.

## 3. Candidates

**Input.**

1. A unit column on `ContinuousMetricConfig` (`unit_col`, e.g. `variant_user_pseudo_id`). Per
   transaction the engine computes (Sᵢ, Nᵢ) per unit and runs the ratio test; per visitor it sums
   the rows per unit (an empty metric counts as 0) and runs the existing routes on one row per unit.
2. The sufficient sums per arm, for callers that aggregate in the warehouse: a stateless function
   that takes the six numbers per arm.
3. Unit-level rows (Sᵢ, Nᵢ) passed by the caller.

**Test.** The delta-method Wald z, or the same statistic against a t distribution with 2K − 2
degrees of freedom; bias correction of the point estimate (Deng et al. 2018, Algorithm 1) or not.

**Several arms.** A global test of equal ratios: the Wald χ² with K − 1 degrees of freedom, Welch's
heteroscedastic F applied to the ratios and their variances, or the smallest Bonferroni-adjusted
p-value of the comparisons with the control. The engine's other routes report a global test and
comparisons with the control (Bonferroni).

**Without a unit column.** Keep today's numbers and add a diagnostic flag on per-transaction
results; or refuse a per-transaction analysis without a unit column.

## 4. Edge cases

- **A unit in more than one arm**: the randomisation is broken for that unit. Refuse, naming the
  number of such units (the frame should be checked for this anyway).
- **Fewer than 2 units in an arm**: no variance; refuse.
- **All dᵢ = 0** (every order of every unit has the arm's average value): v = 0; flag
  `insufficient_variance`, as the frequentist engine does.
- **Per transaction, rows with an empty or zero metric**: not orders; dropped, as today.
- **Per visitor, rows with an empty metric** and a unit id: a visitor without revenue, counted as 0.
- **A missing unit id**: the row cannot be assigned; refuse, naming the count.

## 5. Evidence

Prototype: K buyers an arm; orders per buyer 1 + Poisson(0.2) ("single", mostly one order),
1 + Poisson(1) ("few") or 1 + Geometric(0.25) − 1 ("heavy", mean 4, long tail); log order value
4 + uᵢ + eᵢⱼ with a user effect uᵢ ~ N(0, σᵤ) and eᵢⱼ ~ N(0, 0.8). Both arms are the same (null).
"Engine" is `run_comparison_suite` with its default configuration on the order rows (per
transaction, heuristic route), as shipped.

### 5.1 False positives at a nominal 5% (2,000 experiments a cell, standard error about 0.5 points)

| Buyers an arm | Orders | σᵤ | Engine (order rows) | Welch on order rows | Delta method (z) |
|---|---|---|---|---|---|
| 50 | single | 0 / 0.5 / 1 | 4.6% / 5.6% / 8.4% | 4.4% / 5.2% / 6.8% | 4.8% / 4.9% / 5.5% |
| 50 | few | 0 / 0.5 / 1 | 5.4% / 10.0% / 13.3% | 5.0% / 8.8% / 11.8% | 5.6% / 5.6% / 4.0% |
| 50 | heavy | 0 / 0.5 / 1 | 4.9% / 18.8% / 32.2% | 5.3% / 18.6% / 29.6% | 6.0% / 5.4% / 4.7% |
| 200 | single | 0 / 0.5 / 1 | 4.1% / 6.8% / 7.6% | 4.1% / 6.8% / 7.2% | 4.2% / 6.0% / 5.7% |
| 200 | few | 0 / 0.5 / 1 | 4.2% / 9.5% / 13.7% | 4.1% / 9.0% / 12.2% | 4.2% / 5.5% / 5.3% |
| 200 | heavy | 0 / 0.5 / 1 | 4.6% / 20.0% / 33.0% | 5.0% / 18.8% / 30.8% | 5.4% / 5.8% / 4.8% |
| 1,000 | single | 0 / 0.5 / 1 | 5.3% / 6.1% / 6.5% | 5.4% / 6.2% / 6.5% | 5.4% / 5.0% / 4.6% |
| 1,000 | few | 0 / 0.5 / 1 | 4.6% / 9.1% / 13.5% | 4.3% / 8.8% / 12.6% | 4.3% / 5.1% / 4.6% |
| 1,000 | heavy | 0 / 0.5 / 1 | 5.0% / 18.7% / 34.5% | 5.4% / 16.8% / 30.0% | 5.5% / 4.8% / 4.8% |
| 5,000 | single / few / heavy | 1 | — | 6.4% / 13.8% / 29.2% | 4.3% / 5.0% / 5.2% |

- **The engine is right only when orders are independent** (σᵤ = 0): 4.1–5.4%. With a user effect
  it reaches 5.6–14% when buyers place one or two orders and 19–35% with a long tail of repeat
  buyers. More data does not help: the rate at 1,000 buyers is the same as at 50.
- **The delta method holds in every cell**: 4.0–6.0% (5,000 buyers: 4.0–6.2% over all nine
  order and σᵤ settings), from 50 buyers an arm.
- **A t reference changes nothing**: against t with 2K − 2 degrees of freedom the rates differ from
  z by at most 0.4 points (50 buyers) and not at all from 1,000.

### 5.2 Tails and the relative lift (10,000 experiments a cell)

Under the null, each tail of the delta z test holds 2.1–3.1% against 2.5% in all 18 cells
(50–1,000 buyers, σᵤ 0 and 1): skewed order values do not unbalance the tails at these sizes.

With a true relative lift of 5%, coverage of the 95% interval for the relative lift:

| Buyers an arm | Delta on the ratio (eq. 4) | Delta on the log ratio | Fieller (eq. 2) |
|---|---|---|---|
| 50 | 0.901–0.939 | 0.912–0.942 | 0.940–0.957 |
| 200 | 0.927–0.947 | 0.936–0.948 | 0.945–0.954 |
| 1,000 | 0.944–0.951 | 0.946–0.953 | 0.951–0.955 |

Fieller's interval covers best at small sizes; the delta intervals undercover by up to 5 points
at 50 buyers with a user effect. Deng et al. (2018, Table 1) find the same order on i.i.d. data.

### 5.3 Several arms (5,000 experiments a cell, σᵤ = 1)

| Buyers an arm | Arms | Wald χ² | Welch's F | Smallest Bonferroni p vs control |
|---|---|---|---|---|
| 50 | 3 / 4 | 6.4–6.8% / 8.0–8.3% | 4.8–6.1% / 7.1–7.4% | 3.7–4.2% / 3.1–4.1% |
| 200 | 3 / 4 | 5.7–6.3% / 5.8–6.1% | 4.9–5.2% / 6.1–6.2% | 4.0–4.6% / 3.4–3.8% |
| 1,000 | 3 / 4 | 4.9–5.4% / 5.0–5.7% | 5.5% / 5.4–5.6% | 3.9–4.9% / 3.9–4.2% |

The two omnibus tests run high at 50–200 buyers with four arms (variances estimated per arm); the
Bonferroni minimum of the comparisons with the control holds everywhere, and it is the comparison
an A/B decision rests on.

### 5.4 Runtime

The test is a few sums per arm: microseconds after the per-unit aggregation, which is one group-by.
The prototype grid (36 cells × 2,000 experiments, the engine included up to 1,000 buyers) ran in
under 5 minutes on 8 processes; the delta method alone runs 10,000 experiments a cell in seconds.

## 6. Limits

- **The unit must be the randomisation unit.** With a coarser randomisation (accounts, regions),
  pass that id. A finer one (sessions while users were randomised) understates the variance again.
- **Few units with heavy tails**: the test rests on the central limit theorem for unit totals. It
  holds from 50 buyers an arm on the lognormal worlds above; a few enormous buyers in a small
  experiment can still mislead (C1.11 discusses heavy tails for means).
- **Without the unit id nothing can be fixed**: the engine cannot tell repeat buyers from
  independent orders.
- **Planning and sequential tests** for ratio metrics are other items (B10, B2).
- **Monetary projection** (`run_business_case`) uses per-order means and variances; it is not
  changed here.

## 7. Output

With `unit_col` set, per transaction:

- `test_name` "Delta-method test of ratio of totals" (the approach is echoed as given; the routes
  that model single orders do not run);
- per arm: the ratio, its standard error, the number of units and of orders, in `summary_stats`;
- two arms: the difference with its interval, the relative lift with Fieller's interval, the
  p-value; several arms: the global p-value and one post-hoc row per challenger against the control
  (Bonferroni), each with the difference, relative lift and intervals;
- `analysis_settings` echoes `unit_col`; the input hash covers it.

Per visitor with `unit_col`: the existing result, computed on one row per unit, with a warning
saying how many rows were combined.

The sufficient-sums function returns the same fields from the six numbers per arm.

## 8. Validation

- **Unit tests**: the variance against eq. (6) written out, the sums path against the rows path,
  invariance to adding units without orders, the edge cases of §4, the JSON round trip.
- **Calibration module** `tests/calibration/test_ratio_metrics.py`: the worlds of §5 (orders
  single / few / heavy, σᵤ 0 and 1, 50–5,000 buyers, two to four arms): the false-positive rate
  per tail at most 2.5% within 4 standard errors, coverage of the difference and the relative lift,
  and the engine without `unit_col` as reference rows (the rates of §5.1).
- **R oracle**, notebook 23 (base R): the delta variance against a cluster-robust variance from
  `lm` with the sandwich written out by hand on the order rows, Fieller from its quadratic, and the
  rates of a few cells with R's own draws.
- **Worked case**: Deng et al. (2018, §3.3) describe a simulation, not a data set with published
  numbers; none is planned.

## 9. Sources

- **Deng, Knoblich & Lu (2018)**, *Applying the Delta Method in Metric Analytics: A Practical Guide
  with Novel Ideas*, KDD. Tier 1, open (arXiv:1803.06336). Used: §2.1–2.2 (Fieller's interval,
  eq. (2); the delta method for a percent change, eq. (3)–(4); Algorithm 1 with bias correction;
  Table 1, coverage on i.i.d. data), §3.1–3.2 (randomisation and analysis units; eq. (5) for equal
  cluster sizes, eq. (6) for a ratio of totals), §3.3 (comparison with mixed models; the delta
  method as the sandwich estimator after summarising into sufficient statistics).

## 10. Decisions

Each decision states what was chosen and why; the alternatives follow.

1. **Input: a `unit_col` on `ContinuousMetricConfig`, plus a function on the sufficient sums.**
   The export already carries the user id, and SQL callers can send six numbers per arm.
   Alternatives: only `unit_col`; only unit-level rows passed by the caller.
2. **Per transaction with `unit_col`: the delta-method test of the ratio of totals replaces the
   other routes** (§5.1: 4.0–6.2% where the routes on order rows reach 35%). Alternative: keep the
   routes and only correct their standard errors (none of the order-level models has a cluster
   correction in FOE).
3. **Per visitor with `unit_col`: sum the rows per unit (an empty metric is 0), then the existing
   routes.** Alternative: per visitor ignores `unit_col`.
4. **Reference distribution: z, no bias correction** (§5.1: t changes nothing from 50 buyers; the
   point estimate stays the plain ratio of totals). Alternatives: t with 2K − 2 degrees of
   freedom; Deng's Algorithm 1 with bias correction.
5. **Relative lift: Fieller's interval** (§5.2: 0.940–0.957 at 50 buyers, against 0.901–0.942 for
   the delta intervals). Alternative: the delta method on the log ratio, always bounded.
6. **Several arms: the global p-value is the smallest Bonferroni-adjusted p-value of the comparisons
   with the control** (§5.3: at most 4.9%); post-hoc rows against the control with Bonferroni, as
   the other routes. Alternatives: Welch's F (up to 7.4% at 50 buyers and four arms); the Wald χ².
7. **Without `unit_col`: keep today's numbers and add a diagnostic flag on per-transaction results**
   (`orders_not_clustered`: the orders are treated as independent; pass `unit_col`). Refusing
   would break every current caller, which only a major release may do. Alternatives: refuse in the
   next major release; no flag, docs only.
8. **Edge cases as in §4**: a unit in two arms, a missing unit id or fewer than 2 units in an arm
   refuses; zero variance flags `insufficient_variance`. Alternative: drop units in two arms with a
   warning.
9. **Validation as in §8**: calibration module, R notebook 23. Alternative: calibration only.
10. **Release: an `added` fragment** (a new option, function and flag), plus `changed` for the new
    flag on existing per-transaction results; in the release after stage 3. Alternative: none.
