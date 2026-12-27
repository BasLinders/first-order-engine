# Dunnett's test across arms and a gate from the primary to the secondaries (roadmap items C2.1 and C2.2)

Status: **decisions made 2026-12-27 (§12), the lead option in each. C2.1 and C2.2 implemented
(§13).** Sources checked at the tiers listed in §11. Prototype in §7.

C2.1 and C2.2 are written as one note because they decide one thing: how the familywise error rate
is held over an A/B/n experiment's tests. That means across challengers on the primary metric
(C2.1) and from the primary to the secondary metrics (C2.2). The gate in C2.2 is built on whatever
C2.1 does for the primary, so the two are decided together. They are implemented in two PRs.

## 1. What is missing today

- **Šidák across arms.** With k = (variants − 1) ≥ 2 challengers, `alpha_per_comparison` is
  1 − (1 − α)^(1/k) (`apply_sidak` in `foe/frequentist/inference.py`; `Correction.SIDAK` from
  `correction_for` in `foe/core/settings_echo.py`). It is used by:
  - the fixed-horizon score test (`run_synthesis` in `foe/frequentist/engine.py`);
  - Lin's regression adjustment (`foe/frequentist/adjustment.py`);
  - the exact test (`foe/frequentist/boschloo.py`);
  - decision risk (`foe/frequentist/decision_risk.py`);
  - power planning (`foe/frequentist/power.py`);
  - the group-sequential engines (`foe/sequential/gsd_engine.py`, `foe/sequential/means.py`).

  Šidák is exact for independent comparisons. Comparisons against a shared control are positively
  correlated, so Šidák is conservative: its family error with four equal arms is 4.4%, not 5%
  (§7.1).
- **Bonferroni elsewhere.** The mixture sequential test (`foe/sequential/engine.py`) uses α/k and the
  boundary log(k/α). The continuous engine's lognormal, ratio, gamma and post-hoc comparisons
  (`foe/continuous/`) use α/k.
- **No gate.** B3 corrects the secondaries as one family over metrics and challengers, at α on its
  own, and reports them whatever the primary shows ([metric roles](metric-roles-rope.md) §3.4,
  decision 4). Over the primary and the secondaries together, the familywise error rate is up to
  2α: 8.3–9.7% under the global null with three secondaries (§7.3).
- **Equivalence (C2.3)** needs no new test. B4's `inside` status is the two one-sided tests at the
  interval's level ([metric roles](metric-roles-rope.md) §6.1). §12 decision 14 closes C2.3 on that basis.

## 2. Definitions

Arm 0 is the control, arms 1 to k are the challengers, with nᵢ users each. On the primary metric,
Hᵢ: Δᵢ = 0 for each challenger, with test statistic Zᵢ (challenger minus control over its standard
error). The family's **familywise error rate (FWER)** is P(some true Hᵢ is rejected).

A **single-step** procedure rejects Hᵢ when |Zᵢ| ≥ c, with one critical value c for all i. A
**step-down** procedure orders the |Zᵢ| from largest to smallest and tests each against a critical
value computed on the hypotheses not yet rejected.

## 3. Dunnett's single-step test

### 3.1 The correlation

The comparisons share the control's estimate, so Zᵢ and Zⱼ are correlated. With known variances
and a common variance across arms:

  ρᵢⱼ = λᵢλⱼ,  λᵢ = √(nᵢ / (nᵢ + n₀))

(Ivanchenko & Yamnenko, eq. (2), restating Dunnett (1955); Tamhane & Dunnett (1999), §4.1,
eq. (4.2)). With equal arms ρ = 1/2. A larger control lowers the correlation: with n₀ = √k · n the
loadings fall from 0.71 to 0.58 at k = 4.

For binary data the variances are equal under the global null (every arm has the control's rate),
which is where the FWER is held. Under alternatives the true correlation differs from λᵢλⱼ. That
moves only the error rate of the challengers that are truly null, and §7.2 measures it.

### 3.2 The critical value

A correlation of product form makes the joint distribution one-dimensional to integrate. With U and
V₁, …, V_k independent standard normals, Zᵢ = λᵢU + √(1 − λᵢ²)Vᵢ has the correlation above
(Ivanchenko & Yamnenko, eqs. (9)–(10)). Conditional on U the Zᵢ are independent, so

  P(|Zᵢ| < c for all i) = ∫ φ(u) Πᵢ [Φ((c − λᵢu)/√(1 − λᵢ²)) − Φ((−c − λᵢu)/√(1 − λᵢ²))] du

(Ivanchenko & Yamnenko, eqs. (5)–(6) and (12)–(14), with ν = ∞). Dunnett's two-sided critical value
c solves P = 1 − α. The one-sided c, for `alternative="greater"`, solves

  ∫ φ(u) Πᵢ Φ((c − λᵢu)/√(1 − λᵢ²)) du = 1 − α

(their eqs. (3)–(4)).

The integrand is smooth and the integral is over one dimension, so adaptive quadrature over
u ∈ (−12, 12) with a root finder on c gives c to 1e-10. For k = 10 with unequal arms one critical
value takes 0.36 s (§7.1). With k = 1 both reduce to the normal quantile.

### 3.3 In FOE's per-comparison contract

Every engine takes a per-comparison level and reports `is_significant` as p < `alpha_per_comparison`
and intervals at 1 − `alpha_per_comparison`. Dunnett's single-step test fits that contract
directly:

  α_pc = 2Φ(−c) two-sided, Φ(−c) one-sided.

`is_significant` is then |Zᵢ| ≥ c, and the interval at 1 − α_pc is Dunnett's simultaneous interval.
Their joint coverage is 1 − α under the global null (Tamhane & Dunnett, §3.2). Nothing downstream
changes: B3's guardrails and B4's ROPE read `alpha_per_comparison` and the reported intervals.

The test statistic stays each engine's own (the score statistic, Lin's robust z, and so on). The
critical value assumes they are jointly normal with the correlation of §3.1, as the score test
already assumes for each one alone.

### 3.4 Step-down

The step-down version tests the largest |Zᵢ| against c for all k, the next against c for the k − 1
not yet rejected, and so on. It rejects more than the single-step test (Tamhane & Dunnett, §3.3).
Two things count against it as FOE's default:

- **No compatible intervals.** A step-down rejection gives a lower bound of 0, not an interval of
  the effect's size (Hsu's chapter in the Handbook of Multiple Comparisons, §1.3.3). B3's
  guardrails and B4's ROPE need an interval at the level the test uses.
- **Unequal arms.** With unequal nᵢ the constants depend on which hypotheses remain, and "may not
  control the FWE" in some configurations (Tamhane & Dunnett, §4.3).

§12 decision 3 keeps the single-step test.

## 4. Where Dunnett applies

Dunnett's value needs the correlation of §3.1, which holds when every comparison is "challenger
minus the shared control" with an estimate whose variance scales as 1/n. That holds for:

- the score test, Lin's regression adjustment and decision risk (they share `run_synthesis`'s
  level);
- power planning, whose α must be the analysis's α_pc to plan the same test.

The following keep their corrections:

- **The exact test (Boschloo).** Its p-values are not from a normal statistic; Šidák stays valid,
  as it is for any p-values that are positively dependent.
- **The group-sequential engines.** Their boundaries are computed per comparison from α_pc with
  the spending function. Dunnett with group-sequential boundaries needs a joint integral over arms
  and looks (out of scope; a later item if wanted).
- **The mixture sequential test.** Its always-valid guarantee comes from Ville's inequality on each
  comparison; Bonferroni (log(k/α)) is what that bound supports.
- **The continuous engine's comparisons** (lognormal, ratio, gamma, post-hoc). Their variances
  differ across arms by design (lognormal, Welch), so the correlation is not λᵢλⱼ with weights
  from n alone. Decision 1 keeps Bonferroni; moving them to Dunnett with estimated variances is
  the alternative.
- **The Bayesian split** (1 − 0.95^(1/k) a tail) is not a frequentist correction and is unchanged.

## 5. The gate from the primary to the secondaries (C2.2)

### 5.1 The sequential rejection principle

Goeman & Solari (2010, Theorem 1): a procedure that rejects step by step, with a critical value
for each hypothesis that depends only on the set R already rejected, controls the FWER at α if

- (monotonicity, their condition (2)) a hypothesis's critical value never decreases as R grows;
  and
- (single step, their condition (3)) with R the set of false hypotheses, the probability of
  rejecting a true hypothesis at the critical values for that R is at most α.

### 5.2 The serial gate

The serial gate tests the secondaries only after every challenger's primary is rejected (Goeman &
Solari, §6.1, serial gatekeeping):

- the primary family by Dunnett's single-step test at α (critical values that do not depend on R);
- the secondary family, B3's (metric, challenger) pairs, by Holm at α, but only when every Hᵢ on
  the primary is rejected. Otherwise no secondary is tested.

Monotonicity holds: the secondaries' critical values go from 0 to Holm's α/|unrejected| and only
rise as R grows. The single-step condition holds in both cases. If some primary hypothesis is
true, it is not in R, so the secondaries' critical values are 0 and the condition is Dunnett's
FWER ≤ α. If every primary hypothesis is false, the condition is Bonferroni over the true
secondaries, ≤ α. So the FWER over the primary and the secondaries together is at most α, under
any dependence between the metrics.

What it costs: with k ≥ 2 every challenger must win on the primary before any secondary is
tested. With k = 4 and an effect on every metric, secondary power falls from 58% to 25–31% (§7.3).
With k = 1 the gate is the plain fixed sequence.

### 5.3 The per-challenger graph

A graph (Bretz et al. 2009) holds a weight per hypothesis and passes the weight of each rejected
hypothesis along its edges. As restated by Zhan et al. (Algorithm 1):

1. reject Hⱼ if pⱼ ≤ αⱼ;
2. move its weight: αₗ ← αₗ + αⱼgⱼₗ;
3. update the edges: gₗₘ ← (gₗₘ + gₗⱼgⱼₘ) / (1 − gₗⱼgⱼₗ);
4. repeat until nothing more is rejected.

Weights summing to at most 1, gᵢᵢ = 0 and Σⱼ gᵢⱼ ≤ 1 give strong FWER control under any dependence
(Spiers et al., §2.2). For A/B/n, one graph gives each challenger's primary α/k. A rejected primary
passes its weight to that challenger's secondaries (Holm within them), and a challenger whose
secondaries are all rejected passes its weight on to the other challengers. Its secondary power is
higher than the serial gate's when k ≥ 2 (41–51% against 25–31% at k = 4, §7.3). But the primary
is tested at α/k (Bonferroni), not by Dunnett. So adding a secondary would change the primary's
result: a challenger that Dunnett finds significant could lose it.

### 5.4 Under other corrections in the secondary family

With BH, BY or e-BH as `metric_correction` the secondary family controls the false discovery rate,
not the FWER. The serial gate then holds the FWER over the primary at α whenever some primary null
is true, since no secondary is tested. When every challenger wins on the primary, the secondaries
hold the correction's own rate. The documentation states it this way.

### 5.5 What is not gated

- **Guardrails.** A guardrail is an intersection-union test that blocks a ship. It is not a claim
  of benefit, so it needs no gate ([metric roles](metric-roles-rope.md) §5.1).
- **ROPE statuses.** These are descriptive statuses of an interval at a fixed level, not tests in
  the family. A secondary's ROPE status is reported gated or not as decision 10 states.
- **Bayesian secondaries.** They have no p-values and are reported as today.

## 6. One-sided tests

The primary's `alternative="greater"` uses the one-sided c of §3.2. For k = 1…9 with equal arms it
matches the published one-sided table to three decimals (1.645, 1.916, 2.062, 2.160, 2.234, 2.292,
2.340, 2.381, 2.417; Ivanchenko & Yamnenko, Table 1, ν = ∞). B3 refuses one-sided secondaries, so
the gate is unchanged by this.

## 7. Evidence

Prototype scripts in Python with numerical quadrature. The critical values match the published
two-sided table for k = 1…9 (1.960, 2.212, 2.349, 2.442, 2.511, 2.567, 2.613, 2.652, 2.686;
Ivanchenko & Yamnenko, Table 3, ν = ∞) to three decimals.

### 7.1 Šidák against Dunnett (two-sided, α = 0.05)

Šidák's z and Dunnett's c with equal arms. Šidák's actual family error is the coverage formula
evaluated at Šidák's z. Power is that of each comparison at a design that gives Šidák 80%.

| Challengers | Šidák z | Dunnett c | Šidák's family error | Power with Dunnett |
|---|---|---|---|---|
| 2 | 2.2365 | 2.2121 | 4.71% | 80.7% |
| 3 | 2.3877 | 2.3490 | 4.52% | 81.1% |
| 4 | 2.4909 | 2.4418 | 4.39% | 81.4% |
| 6 | 2.6310 | 2.5670 | 4.20% | 81.7% |
| 10 | 2.7996 | 2.7163 | 3.96% | 82.3% |

For k = 4, α_pc goes from 0.01274 to 0.01462.

With a control √k times larger than each challenger, the correlation is lower and Dunnett's c lies
closer to Šidák's: 2.2206 (k = 2), 2.3685 (3), 2.4710 (4; Šidák's error 4.74%) and 2.7829 (10;
power 80.5%). The gain is largest with equal arms and many challengers: up to 2.3 points of power
at k = 10.

### 7.2 FOE's score test at Dunnett's level

The p-values of `run_synthesis` under the global null, rejected at Dunnett's α_pc, over 10,000
experiments a design (Monte Carlo SE about 0.22 points):

- control rate 1% or 3%;
- 1,000 or 20,000 users an arm;
- k = 2 or 4;
- control equal to a challenger or twice its size.

| | Lowest FWER | Highest FWER |
|---|---|---|
| Dunnett | 4.24% | 5.60% |
| Šidák | 3.91% | 5.53% |

The two highest Dunnett cells were rerun with 40,000 experiments:

- 1%, 20,000 users, k = 4: 4.88% (Šidák 4.30%);
- 3%, 1,000 against 2,000 users, k = 2: 4.81% (Šidák 4.71%).

Both earlier values were noise. At these sizes the score test's own discreteness moves the rate by
more than the switch from Šidák to Dunnett does.

### 7.3 The gate

Gaussian z for a primary and three secondaries, metrics correlated ρ ∈ {0, 0.5} across arms,
challengers sharing the control, 20,000 experiments a cell. The primary uses Dunnett in "none" and
"serial", and α/k in "graph"; the secondaries use Holm.

FWER over the primary and secondaries:

| Scenario | No gate (B3) | Serial | Graph |
|---|---|---|---|
| Global null | 8.3–9.7% | 4.98–5.22% | 4.30–5.12% |
| Effect on the primary, secondaries null | 4.1–4.8% | 1.8–4.1% | 2.4–4.1% |

Secondary power with an effect on every metric (z shift 3.0 on the primary, 2.8 on the
secondaries):

| Challengers, ρ | No gate | Serial | Graph |
|---|---|---|---|
| 1 | 74.9% | 63.6% | 63.6% |
| 2, ρ = 0 | 67.9% | 45.0% | 53.4% |
| 4, ρ = 0 | 58.5% | 25.0% | 40.9% |
| 4, ρ = 0.5 | 58.2% | 31.3% | 50.5% |

With an effect on the secondaries only, every gate blocks them: power 3–4% at k = 1 and about 0 at
k = 4. That is the gate's purpose: no secondary claim without the primary's.

## 8. Edge cases

- **k = 1:** Dunnett's c is the normal quantile; `Correction.NONE` is reported as today. The gate is
  the fixed sequence.
- **Unequal arms:** λᵢ from the users actually analysed in each arm, so c is computed per analysis.
  Planning uses the planned sizes.
- **Very large k** (> 20): quadrature cost grows linearly with k. Still well under a second; no cap
  beyond the existing variant limits.
- **An arm with no users:** the engines already refuse it before any level is computed.
- **Gate with no secondaries:** nothing changes.
- **Gate with a primary from the exact test, group-sequential or mixture sequential test:** the
  primary family uses that method's own correction (Šidák or Bonferroni), which also satisfies the
  single-step condition. The gate applies unchanged.
- **Bayesian primary:** no p-values. The gate needs a frequentist primary, so a Bayesian primary
  with secondaries is reported ungated, as B3 does now, and the settings echo says so.
- **Plan check:** the gate setting is part of `AnalysisPlan`. A call that differs is refused, as for
  `metric_correction`.

## 9. Output and API

As decided in 4, 7, 8 and 9:

```text
Correction gains DUNNETT ("dunnett").
correction_for(num_variants) → DUNNETT for ≥ 3 variants on the engines of §4; the other engines
  echo their correction as now (SIDAK or BONFERRONI).
AnalysisSettings.alpha_per_comparison = 2Φ(−c) (or Φ(−c) one-sided), as now a single float.
New primitive foe/stats/dunnett.py:
  dunnett_critical(loadings, alpha, two_sided) -> float
  dunnett_alpha(n_control, n_challengers, alpha, two_sided) -> float

analyze(..., metric_gate="serial" | "none")      default "serial" when secondaries are given
AnalysisPlan.metric_gate
SecondaryMetric gains: gated: bool               True when the gate stopped the family
  adjusted_p_values stay as computed; significant is all False when gated
AnalysisSettings gains metric_gate.
```

## 10. Validation

- **Oracle (R, base):** the coverage integral with `integrate` and `uniroot`, for c and α_pc at
  k = 1…10, equal and unequal arms, one- and two-sided; a Monte Carlo check of the coverage with
  `chol` draws (10⁶ draws, within 3 SE). New parts in a notebook (26).
- **Hand-computed cases:** the published table values of §6 and §7 for equal arms (to three
  decimals); k = 1 gives the normal quantile; the gate on a hand-made set of p-values (primary all
  rejected, one not rejected).
- **Calibration** (new module `test_dunnett_rates`): the score test's FWER under the global null at
  Dunnett's level over the designs of §7.2, at most 5% within Monte Carlo error. The gate's FWER
  over the primary and secondaries under the global null and with the primary true (§7.3), at most
  5%. Each module timed on one design first, to stay within minutes.
- **Property tests:** c is invariant to the order of the challengers; c increases with k and
  with the control's size (lower correlation, closer to Šidák); Dunnett's α_pc ≥ Šidák's for every k and set of sizes.

## 11. Sources

- **Dunnett (1955)**, *A multiple comparison procedure for comparing several treatments with a
  control*, JASA 50. Paywalled; tier 2, checked via the two open sources below; equation numbers
  of the original as they cite them.
- **Ivanchenko & Yamnenko (2026)**, *Dunnett's and Tukey's procedures under mixed model covariance
  structures: dimensional reduction of multivariate-t integrals*, arXiv:2610.26115 v1 (CC BY 4.0).
  Open. Used: eqs. (1)–(6) (the statistics, the correlation as Dunnett's eq. (2), one- and
  two-sided conditions as Dunnett's eqs. (4) and (5)), eqs. (9)–(14) (product correlation and the
  one-dimensional integral), Tables 1 and 3 (ν = ∞).
- **Tamhane & Dunnett (1999)**, *Stepwise multiple test procedures with biometric applications*,
  Journal of Statistical Planning and Inference 82, 55–68 (author's copy). Used: §3.2 (single
  step, adjusted p-values, simultaneous bounds), §3.3 (step-down), §4.1 eq. (4.2) (unequal arms),
  §4.2–§4.3 (unequal arms, and the caveat that the step-down may not control the FWE).
- **Finner, Tang, Cui & Hsu**, *Partitioning for confidence sets, confident directions, and
  decision paths*, chapter in the Handbook of Multiple Comparisons (draft of September 2020,
  author's page). Used: §1.3.3 (step-down Dunnett and its intervals).
- **Goeman & Solari (2010)**, *The sequential rejection principle of familywise error control*,
  Annals of Statistics 38(6); arXiv:1211.3313 v1. Open. Used: Theorem 1, conditions (2) and (3);
  §6.1 (serial and parallel gatekeeping); §6.2 (graphs).
- **Bretz, Maurer, Brannath & Posch (2009)**, *A graphical approach to sequentially rejective
  multiple test procedures*, Statistics in Medicine 28. Paywalled; tier 2, checked via **Zhan,
  Hartford, Kang & Offen**, *Optimizing graphical procedures for multiplicity control in a
  confirmatory clinical trial via deep learning*, arXiv:1908.10262 v2 (Algorithm 1, the weight and edge updates) and
  **Spiers, Grayling, Wheeler & Mander (2026)**, *Gain-function optimisation of graphical multiple
  testing procedures for confirmatory clinical trials*, arXiv:2609.19994 v1, §2.2 (constraints and
  FWER control). Equation numbers of the original not verified.

## 12. Decisions

Made 2026-12-27: the lead option in each. Each states what was chosen and why, then the
alternatives.

1. **Scope of Dunnett: the score test, Lin's adjustment, decision risk and power planning** (§4).
   These share `run_synthesis`'s level and their statistics have the correlation of §3.1. The exact
   test and the group-sequential engines keep Šidák; the mixture sequential test and the continuous
   engine keep Bonferroni. Alternative: also the continuous delta-method comparisons, with
   λ from estimated variances.
2. **Correlation from the sample sizes** (λᵢ = √(nᵢ/(nᵢ + n₀))), exact under the global null for
   binary data and free of the data's rates. Alternative: from the estimated variances of each
   arm, which tracks the correlation under alternatives but makes the level depend on the outcomes.
3. **Single-step, not step-down** (§3.4): intervals at the test's level for B3 and B4, and FWER
   control with unequal arms. Alternative: step-down as an option, `is_significant` only, with
   intervals still at the single-step level.
4. **Reporting:** `Correction.DUNNETT`; `alpha_per_comparison` = 2Φ(−c), so every consumer of the
   per-comparison level works unchanged; `rule_version` unchanged (the rule is not changed; the
   level is). Alternative: a separate field for the critical value, with `alpha_per_comparison`
   kept as Šidák for comparison.
5. **The Bayesian split is unchanged** (§4). It is not a frequentist correction.
6. **One-sided c** from the one-sided condition (§6) for `alternative="greater"`.
7. **Numerics in `foe/stats/dunnett.py`**: adaptive quadrature and a root finder from scipy, as
   only `foe/stats/` may import it. Alternative: fixed Gauss–Hermite nodes in NumPy alone (faster,
   but needs an accuracy check on the tails for large k).
8. **The gate: serial** (§5.2). It needs no change to the primary, which stays at Dunnett's level,
   and holds the FWER at α under any dependence. Alternatives:
   - the per-challenger graph (§5.3): more secondary power when k ≥ 2, but the primary at α/k
     changes when secondaries are added;
   - no gate, as B3 does now (FWER up to 2α).
9. **Gate on by default when secondaries are given** (`metric_gate="serial"`), with `"none"` as the
   option. B3 is not released yet, so no released behaviour changes. Alternative: off by default.
10. **Guardrails and ROPE statuses are not gated** (§5.5). A gated secondary keeps its adjusted
    p-values and ROPE status in the output, with `gated` True and `significant` all False.
11. **Under BH, BY or e-BH** the gate is allowed and the guarantee is stated as in §5.4: FWER when a
    primary null is true, the correction's own rate when all are false.
12. **Two PRs:** (a) Dunnett (§3, §4, §6); (b) the gate (§5).
13. **Release:** Dunnett is a `changed` fragment, since the same call gives a slightly more
    powerful test and a new `Correction` value. The gate extends B3's unreleased `added` fragment.
    `schema_version` unchanged.
14. **C2.3 (equivalence, TOST) is covered by B4.** `inside` at the interval's level is the two
    one-sided tests at α/2 a side. The roadmap marks C2.3 done with a pointer to B4; no code.
    Alternative: keep C2.3 open for a separate equivalence p-value.

## 13. Settled during implementation

### 13.1 C2.1

- **Numerics in NumPy.** Only `scipy.special` and `scipy.optimize` may be imported in `foe/stats/`
  (`tests/test_dependency_boundary.py`), so the coverage integral is not computed by adaptive
  quadrature from scipy (decision 7) but by adaptive Gauss–Legendre in NumPy: 20 and 40 nodes on a
  panel, bisected until they agree to 1e-13, on (−12, 12) split at ±c/λᵢ where the integrand
  steps. The root is found by `brentq` between the unadjusted quantile and Bonferroni's. It
  agrees with scipy's adaptive quadrature to 4e-13 and with R's `integrate` to 1e-12, and takes
  1.5 ms (2 challengers) to 11 ms (10 challengers). Results are cached on the loadings rounded to
  12 digits.
- **`apply_dunnett(alpha, sizes, alternative)`** in `foe.frequentist`, next to `apply_sidak`,
  which stays for the exact and group-sequential tests. An empty challenger cannot be rejected
  and leaves the family; with an empty control nothing can be rejected and the level is
  Šidák's. `LESS` uses the one-sided critical value, as `GREATER` does.
- **Lin's adjustment** takes the sizes from the rows the fit uses (complete in outcome,
  covariate and variant), so missing values move the level as they move the fit.
- **Power planning.** `calculate_analytical_power` takes the level from its caller, and decision
  risk passes Dunnett's level. The pre-test planner (`get_z_alpha`) plans A/B/n tests at the
  worst-case step of Holm's critical values, which is Bonferroni's α/k. That is more conservative
  than both Šidák's and Dunnett's level, so planned sizes stay on the safe side. It was left
  unchanged in C2.1 and moved to Dunnett's level in C2.2 (§13.2).
- **Echo.** `correction_for(num_variants, dunnett)` gives `Correction.DUNNETT` for the score test
  and Lin's adjustment, `SIDAK` for the exact test; the group-sequential and mixture sequential
  engines echo theirs as before.
- **Calibration module** `tests/calibration/test_dunnett_rates.py`: the score test's
  familywise error under the global null at Dunnett's level over the designs of §7.2, plus
  one-sided designs with four challengers; 20,000 experiments a design, 0.3 s in all. The
  largest rate is 5.12% (gate 5% + 4 MC SE); Šidák's rates on the same draws, 3.9–4.9%, are
  reference rows. The fixed-horizon and Lin calibration modules reproduce the engines at
  Dunnett's level; their results are unchanged (1,362 passed, 46 expected failures and the same
  69 unexpected passes as before).
- **R notebook 26**: 954 checks in base R, about 20 s (§10). Notebooks 01, 11, 13, 14, 17 and 25
  compute Dunnett's level in R in place of Šidák's for the score test and Lin's adjustment, with
  their check counts unchanged.

### 13.2 C2.2

- **API.** `analyze(..., metric_gate=...)` takes `MetricGate.SERIAL` (`"serial"`) or `NONE`
  (`"none"`); `AnalysisPlan.metric_gate` fixes it in advance, and a call that differs from the plan
  is refused. The plan prunes the field when it is unset, so plans without it keep their hash.
  `AnalysisSettings.metric_gate` echoes the gate used. Without secondaries the argument is refused.
- **Default.** Serial, as decided (decision 8). A Bayesian primary has no test that rejects, so its
  default is none, and an explicit serial with it is refused rather than closing the gate for
  good.
- **When the primary rejects.** The gate opens when every challenger's primary test rejects at the
  primary's own per-comparison level: `is_significant` for the fixed-horizon and exact tests; for
  the mixture sequential test, any look whose status is `winner` or `significant_loss`; for the
  group-sequential test, any look whose status is `significant`. A rejection in either direction
  counts: the gate closes a test of the secondaries, not a decision to ship.
- **What a closed gate changes.** Each `SecondaryMetric` keeps its effects and adjusted p-values,
  so the evidence stays visible. `significant` becomes false (an untested effect stays `None`),
  and the new field `gated` is true. Guardrails and ROPE statuses are not gated: a guardrail must
  hold on its own (§4 of the metric-roles note), and a ROPE status is an interval statement,
  not a test in the family.
- **Planner.** The pre-test planner follows the analysis. `get_z_alpha` gains `allocation` and
  `correction`, with Dunnett as the default for three or more variants. The conversion-metric
  planner (`calculate_fixed_sample_size`, `calculate_mde_table`, and `calculate_mde_from_forecast`
  without a CV) plans at Dunnett's level, as the score test analyses. The continuous planner
  keeps Bonferroni's α/k, as the continuous engine analyses. Planned sizes for conversion metrics
  fall by about 2% with two equal challengers and 3% with four (5%, 80% power).
- **Calibration module** `tests/calibration/test_metric_gate_rates.py`: a primary at 10% and three
  secondaries at 5%, 20% and 30%, linked by a Gaussian copula (correlation 0 and 0.5), 4,000
  visitors an arm, one, two and four challengers, 4,000 experiments a design, about 2 minutes.
  The familywise error over the primary and the secondaries with the gate, under the global null
  and with an effect on the primary only, is 3.5–5.45% (gate 5% + 4 MC SE). Without the gate,
  under the global null, it is 7.95–9.3%. Reference rows: secondary power with effects on every
  metric falls from 89.6% to 88.5% with one challenger, from 87% to 83–84% with two, and from 85%
  to 75% with four, because every challenger's primary must reject. With effects on the
  secondaries only, the gate blocks them (4% with one challenger, 0 with four). The B3
  calibration module (`test_metric_role_rates.py`) checks the corrections alone, with the gate off.
- **R.** Notebook 25 gains part H: the gate written out on the primary's score test
  (`prop.test`'s statistic with the factor N/(N−1)) at Dunnett's level computed in R. It adds
  720 checks, for 12,979 in all, about 10 s, and the gate opens in 33 of 60 cases. Part C runs
  with the gate off, to check the corrections alone. Notebook 05 checks the binomial planner
  against R at Dunnett's level computed in R for three or more variants: 121 checks, unchanged
  in number.
