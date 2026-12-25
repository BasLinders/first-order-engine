# Metric roles, corrections across metrics and a region of practical equivalence (roadmap items B3 and B4)

Status: **decisions made 2026-12-24 (§12), the lead option in each. B3 implemented (§13); B4
implemented 2026-12-25 (§14).** Sources checked at the tiers listed in §11. Prototype in §7.

B3 and B4 are written as one note because they share an input and a construction. A guardrail's
non-inferiority margin and the ROPE's limits are both "the smallest effect that matters", set
before the data, and both are decided by where an interval lies relative to fixed limits.

## 1. What is missing today

- **One metric per analysis.** `analyze()` analyses one conversion metric. `AnalysisResult` has
  `secondary` and `guardrails` fields, left empty by A4b until this item
  ([analyze facade](../design/analyze-facade.md), decision 7).
- **Corrections only across arms.** `alpha_per_comparison` is Šidák-adjusted across challengers
  (`Correction.SIDAK`). Nothing corrects across metrics. `foe/stats/multiple_testing.py` has
  Benjamini–Hochberg, used only by the interaction screen; `foe/pretest/core.py` has a Holm
  critical value for planning. There is no Holm, Benjamini–Yekutieli or e-BH on results.
- **Guardrails without a decision.** `compute_non_inferiority` tests one conversion rate against a
  margin with a Wald statistic. Nothing classifies a guardrail as regressed, non-inferior or
  inconclusive, and the recommendation (A2) does not look at guardrails.
- **No direction.** Every metric is taken as higher-is-better
  ([recommendation](../design/recommendation.md) §2). Refund rate, bounce rate or latency are not.
- **"No effect" is not separated from "no effect shown".** A non-significant result gives
  `do_not_ship`, whose rationale says "no benefit shown". With no ROPE, FOE cannot say "the effect
  is too small to matter" (recommendation §4).

## 2. Definitions

An experiment has arms 0 (control) to k and metrics 1 to M. For metric j and challenger i,
Δᵢⱼ is the effect on the scale the caller chooses: the difference (challenger minus control) or
the relative lift. Each metric has a **direction**, higher-is-better or lower-is-better; for a
lower-is-better metric every statement below applies to −Δ.

Each metric has one **role**:

- **primary**: one metric, the one the decision is about. It is tested as today.
- **secondary**: supporting metrics. Each gets a test of H₀: Δᵢⱼ = 0, corrected as a family (§3).
- **guardrail**: metrics that must not get worse by more than a margin mⱼ > 0. Each gets a test of
  non-inferiority, H₀: Δᵢⱼ ≤ −mⱼ against H₁: Δᵢⱼ > −mⱼ (§5).

Error rates over a family of hypotheses H₁ … H_m, of which those in I are true:

- **familywise error rate (FWER):** P(some Hᵢ, i ∈ I, is rejected) (Bartroff & Lai, eq. (1.1)).
- **false discovery rate (FDR):** E[V / max(R, 1)], V the true hypotheses rejected and R all
  rejections (Wang & Ramdas, §3).

## 3. Corrections across metrics

### 3.1 Holm

Order the p-values p₍₁₎ ≤ … ≤ p₍ₘ₎. For j = 1, …, m: if p₍ⱼ₎ ≥ α/(m − j + 1), accept
H₍ⱼ₎, …, H₍ₘ₎ and stop; otherwise reject H₍ⱼ₎ and go on (Bartroff & Lai, §2, eq. (2.2)). In the
notation of Goeman & Solari (2010, §3), the critical value of a hypothesis after the set R has been
rejected is α/|H ∖ R|.

Holm controls the FWER at α with **no assumption on the dependence** between the p-values, only
that each is valid: P(p̂ᵢ ≤ α | Hᵢ) ≤ α for all α (Bartroff & Lai, §2, eq. (2.1)). It rejects
everything Bonferroni rejects, and more.

**Adjusted p-values.** The adjusted p-value is the smallest α at which the hypothesis is rejected.
Holm's rule rejects H₍ⱼ₎ at α exactly when (m − i + 1)·p₍ᵢ₎ < α for every i ≤ j, so

  p̃₍ⱼ₎ = max_{i ≤ j} min(1, (m − i + 1)·p₍ᵢ₎).

This is derived here from the rule; the oracle (§10) checks it.

### 3.2 Benjamini–Hochberg and Benjamini–Yekutieli

BH rejects the k̂ smallest p-values, k̂ = max{k : p₍ₖ₎ ≤ αk/m} (Wang & Ramdas, eq. (3);
Blanchard & Roquain, Definition 3.1 with β(r) = r). Its adjusted p-value, by the same argument as
above, is p̃₍ₖ₎ = min_{j ≥ k} min(1, m·p₍ⱼ₎/j), which `benjamini_hochberg` already computes.

- **Validity.** FDR ≤ (m₀/m)·α when the p-values are independent or PRDS on the true nulls
  (Wang & Ramdas, Theorem 1; Blanchard & Roquain, Definition 3.5 and Theorem 4.1). For arbitrary
  dependence the bound is ℓₘ·(m₀/m)·α with ℓₘ = Σᵢ₌₁ᵐ 1/i (Wang & Ramdas, Theorem 1), and the
  factor ℓₘ "cannot be improved in general" (after eq. (4)). Under PRDS the bound (m₀/m)·α is
  attained when the null p-values are independent and uniform (Theorem 1).
- **Where PRDS holds.** One-sided p-values from positively correlated, jointly Gaussian
  statistics are PRDS (Wang & Ramdas, Fact 1). Two-sided p-values, or statistics with negative
  correlations, are not covered. Both occur here: secondary tests are two-sided, and in the
  prototype the z statistics of revenue per order and orders per buyer correlate at −0.2 (§7.2).
- **BY** runs BH at α/ℓₘ and controls the FDR at α under any dependence (Wang & Ramdas, eq. (4)
  and Theorem 1; Blanchard & Roquain, §3.1, the "distribution-free linear step-up"). With five
  metrics ℓ₅ = 2.28.

### 3.3 e-BH, for the sequential tests

An e-value is a non-negative E with E[E] ≤ 1 under the null. e-BH rejects the k* hypotheses with
the largest e-values, k* = max{k : k·e₍ₖ₎/K ≥ 1/α}, e₍ₖ₎ the k-th largest (Wang & Ramdas,
eq. (1); eq. (5) with boosting). It controls the FDR at (K₀/K)·α under **any dependence**
(Theorem 2).

The likelihood ratio is a non-negative martingale with initial value 1 under a point null, so by
optional stopping the likelihood ratio at a stopping time is an e-value (Wang & Ramdas, §2,
item 3). The mSPRT's Λ is such a mixture likelihood ratio (Fact 1 and Example 3 there, for normal
statistics). So **Λ at the look where the analysis stops** can enter e-BH across metrics, whatever
the metrics' dependence and whenever the caller stops. Two caveats:

- FOE's mSPRT uses a plug-in variance, so Λ is an e-value only asymptotically, with the same
  standing as its other guarantees ([sequential-means](sequential-means.md) §3.2,
  [sequential-p-values](sequential-p-values.md)).
- The always-valid p-value is 1/max Λ over the looks so far, not 1/Λ now. e-BH needs Λ at the
  stopping look. With e = 1/p, e-BH is exactly BH (Wang & Ramdas, §1), with BH's dependence
  conditions.

**Holm on always-valid or repeated p-values** needs no new theory: each is a valid p-value at
any stopping time (C1.17), and Holm needs only that (§3.1).

### 3.4 The family

The family is every (metric, challenger) pair of one role. With k challengers and M secondary
metrics, Holm runs over k·M raw p-values. This replaces Šidák across arms for those metrics:
Holm over the pairs already controls the FWER over arms and metrics together.

The primary is not in the secondary family. Each family is controlled at α on its own, so over
primary and secondaries together the FWER is at most 2α. Holding it at α needs a gate: test the
secondaries only after the primary is rejected (serial gatekeeping, Goeman & Solari 2010, §6.1).
The roadmap puts gatekeeping in C2.2 (§12, decision 4).

## 4. Metric direction

`direction` is higher-is-better (default) or lower-is-better. For a lower-is-better metric, FOE
negates the effect, swaps and negates the interval ends, and keeps two-sided p-values. Only the
words "better", "worse", "harm" and "benefit" depend on it. A one-sided `alternative` is stated
in the metric's own direction.

## 5. Guardrails

### 5.1 Non-inferiority is an intersection-union test

"Every guardrail is non-inferior" is the claim that all of H₀ⱼ: Δⱼ ≤ −mⱼ are false. Its null is
the union of the H₀ⱼ, so it is an intersection-union test: rejecting when every component test
rejects at level αⱼ gives a test of level sup αⱼ, **with no adjustment for the number of
guardrails** (Li et al. 2023, §2.1, Definition 3 and Theorem 2; Berger 1982). The size can be far
below α (Li et al., after Theorem 2), which the prototype shows: 0.01% for three guardrails at the
margin (§7.3).

Correlation between guardrails does not matter for this bound.

### 5.2 One interval, three outcomes

Each guardrail's one-sided test at level α_g is "the lower end of the two-sided 1 − 2α_g interval
is above −m". With the same interval:

| Outcome | Interval (1 − 2α_g, metric's direction) | Claim, at level α_g |
|---|---|---|
| `non_inferior` | lower end > −m | the metric is not worse by m or more |
| `regressed` | upper end < −m | the metric is worse by more than m |
| `inconclusive` | contains −m | neither |

The outcomes exclude each other. The interval that decides a one-sided test at α_g on each end is
the 1 − 2α_g interval (Kruschke 2018, note 1: the interval rule is the two one-sided tests; Li et
al., Introduction and §2.3).

**harm_shown** (A2's term, recommendation §3) is reported next to the outcome: the upper end is
below 0. A guardrail can be `non_inferior` and show harm, when the interval lies between −m and 0:
the metric got worse, by less than the margin.

### 5.3 Level

The interval FOE reports is two-sided at 1 − α, that is α/2 on each side. Using it for guardrails
gives α_g = α/2 (§12, decision 6). The alternative, α_g = α, needs a second interval at 1 − 2α.

### 5.4 What a guardrail can do to a decision

With the outcomes above, A2 can block `ship` in two ways (§12, decision 7):

- **strict:** `ship` needs every guardrail `non_inferior`. The chance of shipping while some
  guardrail is worse by the margin is at most α_g (§5.1). An `inconclusive` guardrail turns `ship`
  into `continue_collecting_data` and adds `guardrail_inconclusive`.
- **lenient:** `ship` is blocked only by `regressed`; `inconclusive` adds `guardrail_inconclusive`
  as a diagnostic. There is no bound on shipping a harmful change: at the margin, a guardrail is
  `regressed` in only 2.5% of experiments (§7.3).

The strict rule costs power that the experiment has to be planned for: with no true change, three
guardrails with a margin of 10% of a 5% rate are all `non_inferior` in 25% of experiments at
20,000 visitors an arm (§7.3).

## 6. Region of practical equivalence (B4)

### 6.1 Statuses

The ROPE is an interval [ℓ, u] with ℓ < 0 < u, on the relative lift or the difference, set before
the data. It applies to the primary metric (and, by option, to secondaries). With the comparison's
interval [L, U] at its reported level:

| Status | Interval | Meaning |
|---|---|---|
| `above_rope` | L > u | the effect is larger than any negligible one |
| `below_rope` | U < ℓ | the effect is worse than any negligible one |
| `inside` | ℓ < L and U < u | the effect is negligible: practically equivalent to 0 |
| `inconclusive` | otherwise | not determined at this sample |

This is Kruschke's HDI+ROPE rule (Kruschke 2018, "The HDI+ROPE decision rule": reject the null
value when the interval falls completely outside the ROPE, accept it when it falls completely
inside, otherwise remain undecided), split by side. For a frequentist interval, `inside` is
equivalence testing by the two one-sided tests (Kruschke, note 1; Li et al., §2.2, eqs. (5)–(6)
and Theorem 4). With the reported 1 − α interval each side is tested at α/2, so `inside` claims
equivalence at level α/2.

The roadmap lists three statuses. `below_rope` is added because with a symmetric ROPE "above or
not" would put a clear loss under `inconclusive` (§12, decision 9).

### 6.2 Per method

| Method | Interval |
|---|---|
| `fixed`, `exact` | `ci_relative` or `ci_diff` (score or Boschloo inversion) |
| `sequential` | the always-valid interval at the look: a status stays valid at any look (C1.17) |
| `group_sequential` | the repeated interval at the look |
| `bayesian` | the equal-tailed posterior interval of the lift at the method's level |
| continuous engines | the comparison's interval; tests without one (rank tests) have no status |

**Bayesian: quantiles, not the highest density interval.** Kruschke's rule uses the 95% HDI. The
HDI is not invariant under reparametrization, so the decision can change with the scale the
effect is written on (log ratio, ratio, relative lift) (Etz et al. 2024, draft, abstract and
"Why is the HRDR incoherent?"). An equal-tailed interval moves with any monotone transform, and
FOE reports relative lifts and log ratios side by side, so it uses quantiles (§12, decision 10).

### 6.3 What the ROPE changes in a decision

`inside` separates "no meaningful effect" from "no effect shown". A significant result can also
be `inside` (the interval lies in (0, u)): significant but negligible. A2 can use the status in
three ways (§12, decision 11). The prototype shows how much data `inside` needs: with a ROPE of
±2% relative on a 3% rate, 1,000,000 visitors an arm give `inside` in 40% of experiments with no
true change (§7.4). Most tests will read `inconclusive`, and that is the honest answer.

The ROPE is not a correction for the winner's curse: a significant estimate is still biased
upward (C7.2).

## 7. Evidence

Prototype script (not in the repository), α = 0.05, seeded; it runs in 5 s. The score statistic
is FOE's (`foe.stats.score`).

### 7.1 Corrections over five correlated metrics (Gaussian z, two-sided)

200,000 experiments a row. Each cell: FWER / FDR / share of real effects found, in %. "2 of 5
real" has two effects with 80% power each alone.

| Correlation | Effects | None | Bonferroni | Holm | BH | BY |
|---|---|---|---|---|---|---|
| independent | none | 22.9 / 22.9 / – | 5.0 / 5.0 / – | 5.0 / 5.0 / – | 5.1 / 5.1 / – | 2.2 / 2.2 / – |
| independent | 2 of 5 | 14.4 / 6.1 / 80 | 3.1 / 1.6 / 59 | 4.1 / 1.9 / 61 | 7.3 / 3.1 / 66 | 3.0 / 1.3 / 54 |
| ρ = 0.5 | none | 18.2 | 4.1 | 4.1 | 4.5 | 2.0 |
| ρ = 0.9 | none | 10.1 | 2.3 | 2.3 | 3.2 | 1.4 |
| mixed signs | none | 19.9 | 4.5 | 4.5 | 4.8 | 2.2 |
| mixed signs | 2 of 5 | 13.7 / 6.6 / 80 | 3.0 / 1.7 / 59 | 4.0 / 2.0 / 61 | 6.7 / 3.0 / 65 | 2.7 / 1.3 / 53 |

Holm and BH hold their rates in every structure tried, including mixed signs, where BH has no
guarantee. BH finds 4–5 points more of the real effects than Holm and lets the FWER rise above 5%,
as an FDR method does. BY finds about 12 points fewer than BH.

### 7.2 Five user-level metrics, global null

4,000 experiments of 5,000 visitors an arm. Visitors convert at about 4%, with a latent engagement
that also drives page views; buyers place 1 or more orders with lognormal values. The tests: the
score test (conversion), Welch (revenue per visitor, pages per visitor), the delta method (revenue
per order, orders per buyer).

Correlation of the z statistics: conversion with revenue per visitor 0.65, revenue per visitor
with revenue per order 0.71, revenue per order with orders per buyer −0.20, the rest within ±0.15.
FWER (Monte Carlo SE 0.34): none 20.7%, Bonferroni 4.2%, Holm 4.2%, BH 4.3%, BY 1.9%.

### 7.3 Three conversion guardrails

Base rate 5%, margin 0.005 (10% relative), 20,000 visitors an arm, 200,000 experiments a row, the
score test at θ = −m and θ = 0.

| One-sided level | True Δ | P(one `non_inferior`) | P(all three) | P(any `regressed`) | P(any harm shown) |
|---|---|---|---|---|---|
| 2.5% (95% interval) | −m | 2.52 | 0.00 | 7.33 | 95.8 |
| 2.5% | −m/2 | 21.2 | 0.95 | 0.25 | 51.1 |
| 2.5% | 0 | 63.1 | 25.1 | 0.00 | 7.31 |
| 5% (90% interval) | −m | 5.03 | 0.01 | 14.2 | 98.6 |
| 5% | 0 | 74.2 | 40.9 | 0.01 | 14.2 |

At the margin each guardrail is `non_inferior` at its level (2.52%, 5.03%) and all three almost
never are: the intersection-union bound, far from tight. With no true change, some guardrail shows
harm in 7.3% of experiments; Holm across the three brings that to 2.4%.

### 7.4 ROPE on a 3% conversion rate

95% score interval, 40,000 experiments a cell; r the ROPE's half-width, true Δ as a multiple of r.
Shares of `inside` / `above_rope`, in %.

| ROPE | Visitors an arm | Δ = 0 | Δ = r/2 | Δ = r | Δ = 2r |
|---|---|---|---|---|---|
| ±2% relative | 100,000 | 0.0 / 0.3 | 0.0 / 1.0 | 0.0 / 2.4 | 0.0 / 11.7 |
| ±2% relative | 1,000,000 | 40.0 / 0.0 | 19.7 / 0.1 | 2.3 / 2.5 | 0.0 / 69.2 |
| ±2% relative | 5,000,000 | 100 / 0.0 | 79.1 / 0.0 | 2.6 / 2.4 | 0.0 / 100 |
| ±5% relative | 100,000 | 0.6 / 0.0 | 0.2 / 0.1 | 0.0 / 2.4 | 0.0 / 48.2 |
| ±5% relative | 1,000,000 | 100 / 0.0 | 87.1 / 0.0 | 2.5 / 2.5 | 0.0 / 100 |

At the ROPE's edge (Δ = r) both `inside` and `above_rope` occur in at most 2.6% of experiments
(nominal 2.5%), so the statuses hold their level. `inside` needs roughly 10⁶ visitors an arm for a
±2–5% relative ROPE on a 3% rate.

## 8. Edge cases

- **A guardrail or ROPE on a comparison without an interval** (rank tests, a continuous route
  that reports none): refused, `ValueError`.
- **Undefined relative interval** (Fieller with a control rate near 0): the status is
  `inconclusive` and the flag the comparison already carries stays.
- **A metric in two roles**, or two primaries: refused.
- **A margin or ROPE limit of the wrong sign**, or ℓ ≥ u: refused.
- **Bayesian secondaries:** no p-values, so no correction (§12, decision 5).
- **One-sided primary test** (`alternative="greater"`): the ROPE still uses the reported interval;
  its open end makes `below_rope` and `inside` impossible on that side, and the rationale says so.
- **Different methods across metrics** (fixed for the primary, Welch for revenue): allowed when
  every comparison reports its level; mixed levels are refused.
- **Name clash:** the flag `secondary_test_failed` already exists and means a secondary test inside
  the continuous engine could not be computed. It is unrelated to secondary metrics; B3 adds no
  flag with that meaning.

## 9. Output and API

As decided in 1–3:

```text
MetricSpec                     (in AnalysisPlan and in the call)
  name: str
  role: primary | secondary | guardrail
  direction: higher_is_better | lower_is_better
  margin: float | None         guardrails: m > 0, on `scale`
  scale: difference | relative

RopeSettings
  low: float, high: float      low < 0 < high
  scale: difference | relative

SecondaryMetric                (AnalysisResult.secondary, one per metric)
  name, direction
  comparisons: [...]           as the metric's engine returns them
  adjusted_p_values: [float]   one per challenger, after the family's correction
  significant: [bool]
  rope_status: [RopeStatus] | None

GuardrailMetric                (AnalysisResult.guardrails, one per metric)
  name, direction, margin, scale
  comparisons: [...]
  outcomes: [GuardrailOutcome] regressed | non_inferior | inconclusive, one per challenger
  harm_shown: [bool]

AnalysisSettings gains: correction across metrics (holm | benjamini_hochberg |
benjamini_yekutieli | e_bh | none), alpha_guardrail, rope, metric roles.
New flag: guardrail_inconclusive (diagnostic, or gating under the strict rule).
New primitives in foe/stats/multiple_testing.py: holm, benjamini_yekutieli, e_bh.
```

## 10. Validation

- **Oracle (R, base):** `p.adjust` with methods "holm", "BH" and "BY" for adjusted p-values and
  rejections, on hand-made vectors (ties, p = 0 and 1, m = 1) and random ones; e-BH written from
  eq. (1) in base R; non-inferiority and ROPE statuses from score intervals by root finding (the
  notebook that already checks the score interval). A new notebook, 25.
- **Hand-computed cases:** Holm and BH on five p-values worked by hand in the tests; e-BH on five
  e-values; a guardrail at each of the three outcomes; each ROPE status.
- **Calibration** (new module `test_metric_roles`):
  - Holm, BH and BY over correlated user-level metrics under the global null (§7.2), and with some
    effects real: FWER or FDR at most the level, within Monte Carlo error;
  - e-BH over the mSPRT's Λ at a data-dependent stop across correlated metrics;
  - guardrails at the margin: P(`non_inferior`) at most α_g per guardrail, and P(all) at most
    α_g; at Δ = 0 the rate of `regressed` and of harm shown;
  - ROPE at its edges: P(`inside`) and P(`above_rope`) at most α/2, for the fixed, sequential,
    group-sequential and Bayesian methods (the last held to calibration as in C1.7);
  - the recommendation with guardrails and a ROPE: P(`ship`) when a guardrail is at its margin.
- **Property tests:** invariance to the order of metrics and of arms; a lower-is-better metric
  equals the negated higher-is-better one.

## 11. Sources

- **Wang & Ramdas (2022)**, *False discovery rate control with e-values*, JRSS B; arXiv:2009.02824
  v5. Tier 1, open. Used: §1 (e-values, eq. (1), e-BH on 1/p is BH), §2 item 3 (likelihood
  ratios and optional stopping), §3 (BH, eq. (3); BY, eq. (4); Theorem 1; Fact 1, PRDS for
  positively correlated Gaussian statistics), §4.1 eq. (5), §5 Theorem 2.
- **Benjamini & Hochberg (1995)**, JRSS B; **Benjamini & Yekutieli (2001)**, Annals of
  Statistics. Paywalled or not readable by the tools used; tier 2, checked via open sources
  (Wang & Ramdas above; Blanchard & Roquain below); equation numbers not verified.
- **Blanchard & Roquain (2008)**, *Two simple sufficient conditions for FDR control*, Electronic
  Journal of Statistics 2, 963–992; arXiv:0802.1406 v2. Open. Used: Definition 3.1 (step-up; BH
  and BY as its linear cases), Definition 3.5 (PRDS), Theorem 4.1.
- **Holm (1979)**, Scandinavian Journal of Statistics. Paywalled; tier 2, checked via
  **Bartroff & Lai (2011)**, *Multistage tests of multiple hypotheses*, arXiv:1107.1919 v1, §2,
  eqs. (2.1)–(2.2), and **Goeman & Solari (2010)**, *The sequential rejection principle of
  familywise error control*, Annals of Statistics 38; arXiv:1211.3313 v1, §3 (Holm) and §6.1
  (gatekeeping). Equation numbers of the original not verified.
- **Berger (1982)**, Technometrics, and **Berger & Hsu (1996)**, Statistical Science (open on
  Project Euclid, but not readable by the tools used). Tier 2, checked via **Li, Sinks, Sun & Yang
  (2023)**, *On the confidence intervals in bioequivalence studies*, arXiv:2306.06698 v1, §2.1
  (Definition 3, Theorem 2), §2.2 (eqs. (5)–(7), Theorem 4), and Kruschke (2018), note 1.
- **Kruschke (2018)**, *Rejecting or accepting parameter values in Bayesian estimation*, AMPPS
  1(2), 270–280. Tier 1, published version. Used: "The HDI+ROPE decision rule", "The ROPE in
  equivalence testing and noninferiority testing", "Specifying ROPE limits", note 1.
- **Etz, Chávez De la Peña, Baroja, Medriano & Vandekerckhove (2024)**, *The HDI+ROPE decision
  rule is logically incoherent but we can fix it*, draft of 20 February 2024 (NSF public access
  repository). Used: the HDI's lack of invariance under reparametrization, and quantile intervals
  as the fix.

## 12. Decisions

Made 2026-12-24: the lead option in each. Each states what was chosen and why, then the
alternatives.

1. **Scope: B3 and B4 in one item, implemented in two PRs**: (a) corrections, roles, direction and
   guardrails; (b) the ROPE and its use in the recommendation. They share the interval logic,
   the plan fields and the A2 changes. Alternative: separate notes and items.
2. **Where metrics come in: `analyze()` takes the primary's data as today, plus `secondary` and
   `guardrails` as mappings from a name to a comparison result already computed by any engine**
   (conversion, continuous, ratio, Bayesian, sequential), and fills `AnalysisResult.secondary`
   and `guardrails`. Revenue per visitor is the most common guardrail and `analyze()` cannot run
   it itself until it takes continuous metrics. FOE reads each result's p-values, intervals and
   level from its fields and its `analysis_settings`, and refuses a result whose level does not
   match. Alternatives:
   - `analyze()` takes the data of every metric and runs the engines itself: one call and the
     levels are FOE's, but conversion metrics only until A4 takes continuous metrics;
   - a separate function (`assess_metrics`) that returns its own model, leaving the
     `AnalysisResult` fields empty.
3. **Plan:** `AnalysisPlan` gains `metrics: [MetricSpec]`, `correction` and `rope`. The plan check
   (C1.2) adds `metric_added_post_hoc` for a metric in no list, and refuses a role, margin or ROPE
   that differs from the plan. Alternative: settings in the call only.
4. **Family: the secondaries form one family over metrics and challengers, controlled at α on its
   own; the primary is not in it** (§3.4). The secondaries are reported whatever the primary
   shows. The gate that holds the FWER at α over both is C2.2. Alternative: the serial gate now
   (secondaries tested only after the primary is rejected), as in Goeman & Solari (2010, §6.1).
5. **Default correction: Holm**, valid under any dependence (§3.1). Options: BH (more found,
   FDR, guaranteed only under PRDS, which two-sided tests and negative correlations break; it held
   in every structure tried, §7.1), BY (FDR under any dependence, about 12 points fewer found than BH),
   e-BH (the mSPRT's Λ at the stopping look, any dependence), none. Bayesian secondaries are
   reported without correction, with their probabilities. Alternative: BH as the default.
6. **Guardrail level: α_g = α/2, decided on the reported 1 − α interval** (§5.3), so one interval
   serves the test, the guardrail and the ROPE. Alternative: α_g = α with a second interval at
   1 − 2α; more power (all three guardrails `non_inferior` in 41% instead of 25% with no change,
   §7.3) at the cost of two intervals per comparison.
7. **Guardrails in the recommendation: strict** (§5.4): `ship` needs every guardrail
   `non_inferior`; `inconclusive` turns it into `continue_collecting_data` with
   `guardrail_inconclusive`; `regressed` gives `do_not_ship` (`stop_and_rollback` from the
   sequential methods). The rule version goes to "4". It is the only rule with a bound on shipping
   a harmful change. Alternative: lenient, as the A2 note foresaw ("a regressed guardrail will
   block ship"), with `guardrail_inconclusive` as a diagnostic.
8. **No correction across guardrails** for `non_inferior` (intersection-union, §5.1) or for
   `regressed`: a false `regressed` blocks a ship, which errs toward safety. `harm_shown` is
   reported uncorrected. Alternative: Holm on the harm tests (7.3% → 2.4% of experiments with
   three guardrails and no change, §7.3).
9. **Four ROPE statuses**, adding `below_rope` to the roadmap's three (§6.1). Alternative: the
   roadmap's three, with a loss beyond the ROPE as `inconclusive`.
10. **Bayesian ROPE on the equal-tailed interval** at the method's level (§6.2). Alternative:
    Kruschke's HDI, which needs a density estimate from the draws and depends on the scale.
11. **ROPE in the recommendation:** `ship` needs a significant benefit that is not `inside`; a
    significant but `inside` result gets `do_not_ship` with "the effect is within the ROPE"; a
    non-significant `inside` result gets `do_not_ship` with "practically equivalent" instead of
    "no benefit shown". `above_rope` is reported, not required. Alternatives:
    - `ship` needs `above_rope` (practical significance shown; much less power);
    - the ROPE reported only, the actions unchanged.
12. **ROPE scale: relative lift by default**, difference by option. A/B practice states minimum
    effects in relative terms, and FOE reports `ci_relative` for every frequentist method.
    Alternative: the difference by default, which has an interval in every engine.
13. **Release:** `added` fragments; `rule_version` "4" is a `changed` fragment, since the same call
    with guardrails can give a different action. No field removed; `schema_version` unchanged.

## 13. Settled during implementation (B3)

The design of §9 holds, with these points settled while writing the code:

- **A common input.** Every engine's result is read into a `MetricEffect` per challenger:
  estimate, interval, the interval's one-sided level `alpha_side`, p-value and, for the mSPRT,
  the e-value exp(Λ) at the last look. `SecondaryMetric` and `GuardrailMetric` carry `effects`
  instead of the engine's own comparisons, so a lower-is-better metric can be turned around in
  one place and a caller can pass effects built by hand.
- **Levels per method.** The fixed, exact, continuous and group-sequential (repeated) intervals
  are two-sided, so `alpha_side` is half the per-comparison level. The mSPRT's always-valid
  interval holds Ville's bound at the full per-comparison level at each end, so its `alpha_side`
  is that level, not half of it. A guardrail's `alpha` is the largest `alpha_side` of its effects,
  echoed as `AnalysisSettings.guardrail_alpha`.
- **Continuous results** are read from `mean_comparisons` (lognormal and delta-method routes). The
  p-value counts per challenger only with one challenger. The Welch route reports no interval per
  challenger and is refused, with a message that says so.
- **Refusals.** A source analysed at an alpha above the primary's; a one-sided secondary (its
  p-value is not the two-sided one the family assumes); a guardrail without an interval (a
  Bayesian result; as a secondary it is reported untested); the mSPRT on the relative scale (it
  has no relative interval); a spec or correction that differs from the plan's; e-BH with an
  effect that has no e-value.
- **Direction of the primary** is not supported yet: the primary is higher-is-better, as before.
- **Flags.** `guardrail_inconclusive` is diagnostic. The recommendation acts on the guardrail
  outcomes directly (decision 7), so the flag is not repeated among the diagnostic flags named in
  the rationale. Each metric row has its own `risk_flags`, copied from its source.
- **Calibration module** `tests/calibration/test_metric_role_rates.py` (test basenames are unique
  across the suite). Over 2,000 to 4,000 replicates per design, the largest gated rates are
  Holm 5.1% and BH 5.2% at a nominal 5%, a guardrail at its margin `non_inferior` in up to 2.7% at
  2.5%, and `ship` with a guardrail at its margin in 2.5%. e-BH over the mSPRT is conservative
  (at most 0.1%) at τ = 1e-4.
- **R notebook 25**: 11,029 checks in base R (§10).

## 14. Settled during implementation (B4)

The design of §6 and §9 holds, with these points settled while writing the code:

- **Where the statuses live.** `analyze(rope=RopeSettings(low, high, scale))` fills
  `AnalysisResult.rope`, a `PrimaryRope` with the limits and, per challenger, the `MetricEffect`
  it was judged on and its `RopeStatus`; `AnalysisSettings.rope` echoes the settings. The primary's
  interval is read with the reader of the secondary metrics (§13), so each method uses the interval
  of §6.2: the always-valid and repeated intervals at the last look, which hold at any look.
- **The mixture sequential test on the relative scale is refused**, as for guardrails (§13): it
  reports no relative interval, so its ROPE needs `scale="difference"`.
- **The Bayesian level.** `BayesianResult` gains `ci_relative`, `ci_diff` and `credible_level`,
  the weighted quantiles of the draws (both the conversion model and the model of means). The
  level is 0.95^(1/k) for k challengers, so each tail holds (1 − 0.95^(1/k)) / 2, as the fixed
  method's interval at alpha 0.05 with the Šidák split; "the method's level" of decision 10 is
  read this way because the Bayesian method has no alpha. Because a Bayesian result now has an
  interval, it can also serve as a guardrail; a result written before B4 has none and is refused
  as before.
- **Secondaries.** A secondary's ROPE is `MetricSpec.rope = (low, high)`, on the spec's scale and in
  the metric's direction; a guardrail or primary spec with one is refused. `SecondaryMetric` gains
  `rope` and `rope_status`.
- **An effect without an interval** (an undefined relative interval, §8) is `inconclusive`; a
  metric with no interval for any challenger is refused.
- **The plan.** `AnalysisPlan.rope`; a call's ROPE that differs from the plan's is refused (decision
  3). A ROPE the plan lacks is recorded as a plan deviation without a flag: it can only hold back a
  ship or end a test for equivalence, never produce a ship. Plans without one keep their hash.
- **The recommendation** applies the ROPE before the guardrails (decision 11), not where the
  primary already holds every challenger, nor to a challenger with `insufficient_variance` or with
  harm shown. Its evidence adds `rope_status`, `rope_ci_low` and `rope_ci_high`. `rule_version`
  stays "4": B3 and B4 are released together.
- **Calibration** (`test_metric_role_rates`, part ROPE): 4,000 replicates a design on a 3% rate,
  200,000 visitors an arm, a ROPE of ±5% relative (±0.15 points for the mixture sequential test),
  the true effect at each edge. The largest gated rates are 2.6% at a nominal 2.5% for the fixed
  method and 2.8% for the Bayesian method (1.5% at 1.27% for both with two challengers), 2.2% for
  the group-sequential method, and at most 0.4% at 5% for the mixture sequential test, whose
  always-valid interval is wide. With no true change, `inside` is reached in 58% (fixed), 59%
  (Bayesian), 56% (group-sequential) and 2% (mixture sequential) of experiments.
- **R notebook 25**, parts F and G (422 checks): each status from the skewness-corrected score
  statistic at the ROPE's two limits (the two one-sided tests, no interval built), the rule of
  decision 11 written out, and the Bayesian interval against quantiles of the posterior computed
  on a grid.
