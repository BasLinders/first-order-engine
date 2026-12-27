# Non-compliance and triggered analysis (roadmap items C2.4 and C2.5)

Status: **decisions made 2026-12-27 (§12), the lead option in each. C2.4 and C2.5
implemented (§13).** Sources checked at the tiers listed in §11.
Prototype in §7.

C2.4 and C2.5 are written as one note because they answer one question: what to report when not
every assigned user meets the change. In C2.4 the experiment logs who was exposed, but only in
the arm that can expose them; in C2.5 it logs who would have been exposed in every arm (the
trigger). The two need the same inputs (per arm, the users in the subset and their outcomes) and
estimate the same effect when both logs exist (§5). They are implemented in two PRs.

## 1. What is missing today

- `analyze()` compares every assigned user (intention to treat, ITT). When only some users in
  the challenger arm see the change (a page they never reach, a feature that needs a later
  release, a component that fails to load), the ITT effect is the effect on the exposed users
  diluted by everyone else. It is the right test of "does assigning the change move the metric",
  but its size understates what the change does to the people who see it.
- There is no estimate of the effect on the exposed (C2.4), no analysis of a pre-defined triggered
  subset with a site-wide translation (C2.5), and no check that the subset is the same kind of
  user in every arm.
- Analysing only the exposed users of the challenger against all control users, or the exposed
  users of each arm when exposure depends on the arm, is biased; nothing in FOE warns against it.

## 2. Definitions

Users are assigned at random to arm Z (0 control, 1 a challenger). W ∈ {0, 1} is whether a user
received the change (C2.4: *exposed*; C2.5: *triggered*), Y the outcome. Potential values: W(z)
and Y(z, w). Per arm z, with n_z assigned users:

- ȳ_z = mean of Y, w̄_z = share with W = 1;
- the four cells (W, Y) for a conversion metric; for a continuous metric, per cell the count,
  the sum and the sum of squares. These are sufficient for everything below.

**Compliance types** (Imbens 2014, §4.4, restating Angrist, Imbens & Rubin 1996): by
(W(0), W(1)): never-takers (0, 0), compliers (0, 1), defiers (1, 0), always-takers (1, 1).

**One-sided non-compliance:** control users cannot receive the change, W(0) = 0. There are then
no always-takers or defiers (Imbens 2014, §5.3).

## 3. Non-compliance: the effect on the exposed (C2.4)

### 3.1 Identification

Assumptions (Imbens 2014, §4.2, eq. (4.1) and the following displays; arXiv:2311.17476, §2):

1. **Random assignment:** Z independent of (Y(z, w), W(z)). Holds by design.
2. **Exclusion restriction:** Y(0, w) = Y(1, w): assignment moves the outcome only through
   exposure. In an online experiment: assignment to an arm without exposure (the user never
   reaches the changed page) changes nothing for that user.
3. **Monotonicity:** W(1) ≥ W(0), no defiers. Automatic under one-sided non-compliance.
4. **Relevance:** w̄₁ − w̄₀ ≠ 0 in the population.

Under 1–4 the **complier average causal effect** (CACE, or local average treatment effect) is
identified as the ratio of the two ITT effects (Imbens 2014, eq. (4.3), crediting Imbens & Angrist
1994 and Angrist, Imbens & Rubin 1996; arXiv:2311.17476, eqs. (1)–(2)):

  τ = E[Y(1) − Y(0) | complier] = (E[Y | Z=1] − E[Y | Z=0]) / (E[W | Z=1] − E[W | Z=0])

and the share of compliers is the denominator (Imbens 2014, §4.4: π_c = 1 − π_a − π_n with
π_a = P(W=1 | Z=0), π_n = P(W=0 | Z=1)). Under one-sided non-compliance every exposed user in
the challenger is a complier, so τ is the effect on the users who were exposed: the number a
product team asks for.

Without monotonicity the ratio is a weighted difference of the compliers' and defiers' effects
with weights that can be negative (Imbens 2014, eq. (4.4)). FOE does not report it in that case
(§8).

### 3.2 Estimator and the test of no effect

The Wald estimator τ̂ = (ȳ₁ − ȳ₀) / (w̄₁ − w̄₀) (arXiv:2311.17476, eq. (2)). Its numerator is
the ITT difference that `analyze()` already tests. Since the denominator is not zero under 4,
τ = 0 exactly when the ITT effect is 0: **the test of no effect on the exposed is the test of
no ITT effect.** The CACE adds an estimate and an interval, not a new test, so it needs no new
correction and leaves the primary's decision, the recommendation and the gate of C2.2 unchanged.

### 3.3 The interval

Two constructions:

- **Wald (delta method):** τ̂ ± z · √V̂ / |w̄₁ − w̄₀| with
  V̂ = s²_{B,1}/n₁ + s²_{B,0}/n₀, where B = Y − τ̂W is the adjusted outcome and s²_{B,z} its
  variance in arm z (arXiv:2311.17476, eqs. (7)–(8); its §3.2.2 states that this equals the
  super-population delta-method interval). Always bounded. Its coverage needs the first stage
  to be strong.
- **Test inversion (Anderson–Rubin):** the set of b for which the adjusted outcome Y − bW has
  equal means in the two arms,

    (Δ_Y − b Δ_W)² ≤ z² (v_Y − 2b c_{YW} + b² v_W),

  with Δ_Y = ȳ₁ − ȳ₀, Δ_W = w̄₁ − w̄₀, v_Y = Σ_z s²_{Y,z}/n_z, v_W = Σ_z s²_{W,z}/n_z,
  c_{YW} = Σ_z s_{YW,z}/n_z (arXiv:2311.17476, §3.2.1, with the variances per arm in place of
  its pooled ones; Imbens 2014, §7.5, the statistic and the inversion
  CI = {b : AR(b) ≤ 3.84}, crediting Anderson & Rubin 1949 and Staiger & Stock 1997). This is
  Fieller's construction for the ratio Δ_Y/Δ_W, and FOE already has it:
  `foe.stats.ratio.fieller_interval(Δ_Y, Δ_W, v_Y, v_W, c_YW, z)` (C1.5). Valid whatever the
  strength of the first stage. The set is a bounded interval exactly when the first stage is
  significant, Δ_W² > z² v_W; otherwise it is the whole line or the union of two rays
  (arXiv:2311.17476, §3.2.1: "an empty set, a finite interval, the whole real line, or the
  union of two disjoint infinite intervals"; with v_W > 0 the empty set cannot occur).

At b = 0 the inequality is the unpooled two-sample z-test of the ITT difference, so the exact
inverted set excludes 0 exactly when that test rejects (§3.2).

### 3.4 The relative effect among the exposed

FOE reports a relative lift beside every absolute one. For compliers it is
E[Y(1) | c] / E[Y(0) | c] − 1. Under assumptions 1–3, with the cell means
m_z(w, y) = share of arm z's users in cell (W=w) times their mean outcome (derived here from the
definitions of §2 and the compliance types; not taken from a read source):

  π_c · E[Y(1) | c] = E[YW | Z=1] − E[YW | Z=0]
  π_c · E[Y(0) | c] = E[Y(1 − W) | Z=0] − E[Y(1 − W) | Z=1]

(the always-takers' terms cancel in the first line, the never-takers' in the second). Both are
differences of arm means of per-user quantities, so the ratio has a Fieller interval with the
variances and covariance computed from the cells. Under one-sided non-compliance the first line
is the exposed challenger users' outcome total per assigned user; the second is the control mean
minus the unexposed challenger users' total per assigned user.

The complier baseline E[Y(0) | c] is estimated by a difference of two noisy means and divided by
a small π_c, so this interval is wide: in the prototype it is unbounded in 85–95% of experiments
when 2% of users or fewer are exposed, and in 0.2–0.3% when 10% are exposed at 50,000 users an
arm
(§7.1). That is the information in the data, not a defect of the interval.

### 3.5 Weak first stage

When few users are exposed the ratio is poorly determined. The literature measures this with the
first-stage F statistic, here F = Δ_W² / v_W (one instrument), and a rule of thumb F > 10
attributed to Staiger & Stock (1997) and tabulated by Stock & Yogo (2005). Neither paper could
be read for this note (§11), so the note does not rest on their threshold. What the read sources
do give: the inverted set is unbounded exactly when F ≤ z² (§3.3), and "infinite confidence sets
suggest little or no identification due to weak instruments" (arXiv:2311.17476, §3.2.1).

### 3.6 Several challengers

Each challenger against the control is its own instrument comparison: τᵢ, its interval at the
primary's per-comparison level (`alpha_per_comparison`: Dunnett's for the score test), as B3 and
B4 do for secondaries and the ROPE.

### 3.7 Continuous metrics

Everything above needs per arm the means, variances and covariance of Y and W. W is binary, so
per arm and per exposure group the count, sum and sum of squares of Y are sufficient. The same
formulas apply; only the input differs.

## 4. Triggered analysis and dilution (C2.5)

### 4.1 What makes a trigger valid

A trigger is the condition under which the change *would* show: the user reaches the page, the
query matches, the cart holds the item. It is logged in every arm, in the control
counterfactually ("would have seen it", Deng & Hu 2015, §2: "with proper counterfactual logging,
we should be able to tell whether a feature would be triggered if it were in treatment for
control group"). If the trigger is decided before the change can act, it is a pre-treatment
variable and randomization balances it: the triggered users of each arm are random samples of
the same population, and comparing them is a randomized experiment on that subpopulation.

If the change affects who triggers (users come back more often and trigger later, a faster page
lets more users reach the component), the triggered users differ between arms and the triggered
comparison is biased. In the prototype, a treatment that makes 1% more users trigger, with no
effect on anyone's outcome, gives a triggered test that rejects in 6.1% (20,000 users an arm) and
17.4% (200,000) of experiments at a nominal 5% (§7.2).

### 4.2 The trigger-imbalance check

The share triggered must be equal across arms: H₀: r₀ = r₁ = … = r_k with r_z the trigger rate
among assigned users. Tested with the chi-square test of independence on the arms × (triggered,
not triggered) table (for two arms, the two-proportion z-test), at the SRM check's level (0.01).
This is not the SRM check on the triggered counts: that test compares triggered counts with the
planned split, which mixes a traffic-split problem (already caught on the assigned counts) with a
triggering problem. Conditioning on the assigned counts isolates the latter.

In the prototype the check holds its level (0.89–1.17% at 1%) and detects the 1-point shift above
in 46% of experiments at 20,000 users an arm and in all at 200,000 (§7.2). Roadmap: a gating flag
`trigger_imbalance`, as `srm_detected` is.

### 4.3 The triggered effect

The primary method run on the triggered users' counts: the effect on the triggered population,
with the method's own test, interval, correction and recommendation. Deng & Hu (§1) note that it
is also a test for the site-wide population: "if there is a treatment effect for triggered subset,
there must be a treatment effect for the overall population".

### 4.4 The site-wide (diluted) effect

For a metric that adds up over a user's activity (conversions per user, revenue per user), with no
effect on untriggered users (Deng & Hu 2015, §3.2, formula (1)):

  Δ_overall = Δ_Tr · N_Tr / N

with Δ_Tr the triggered effect (absolute difference of means) and N_Tr/N the share triggered,
pooled over the arms. Deng & Hu §4.4 show it is the variance-reduction estimator with the
trigger-complement metric as covariate and coefficient 1, and that the plain difference of the
per-user metric Y · W between arms is also unbiased for it.

Variance by the delta method, with r̂ the pooled trigger rate:

  Var(Δ_overall) ≈ r̂² Var(Δ_Tr) + Δ_Tr² Var(r̂),   Var(r̂) = r̂(1 − r̂)/N

(Δ_Tr and r̂ are asymptotically independent: r̂ depends only on how many trigger, Δ_Tr only on
outcomes given triggering). The relative site-wide effect divides by the control's all-up mean,
Δ_overall / ȳ₀, with a Fieller interval; the covariance comes from the triggered control users
appearing in both.

For ratio metrics (sessions per user with a session-level trigger, click-through per user) the
translation needs the trigger rate of the denominator per user and is not formula (1) (Deng & Hu,
§3.3, formula (3)). FOE's conversion and per-user continuous metrics are additive, so (1)
applies; ratio metrics are out of scope (§8).

### 4.5 The trigger-complement check

The dilution assumes no effect on untriggered users. Deng & Hu (§3.4, §5.4) check it with a test
on the complement (the untriggered users of each arm). The complement's counts are the all-up
counts minus the triggered ones, so the check costs no new input. A rejection is a diagnostic,
not proof the other way: "we can never prove there is no effect in session-trigger complement"
(§5.4, footnote 7).

## 5. How the two relate

With a counterfactual trigger logged in both arms and one-sided exposure (exposed = triggered in
the challenger, nobody exposed in the control), the compliers are the triggered users, and:

- the CACE τ of §3 and the triggered effect Δ_Tr of §4 estimate the same quantity;
- the ITT effect equals Δ_overall of §4.4.

The triggered analysis is the more precise of the two: it compares triggered with triggered, while
the CACE compares everyone and divides. In the prototype the diluted estimate's standard error is
0.19 of the all-up ITT's at a 2% trigger rate, 0.57 at 20% and 0.86 at 60% (§7.2); the CACE
interval inherits the all-up noise. So: **trigger when the trigger can be logged in the control;
fall back to the CACE when exposure is known only in the challenger.**

## 6. One-sided tests

Unchanged: both effects use the primary's alternative. The inverted set of §3.3 at a one-sided
level is one-sided in the same direction as the ITT test.

## 7. Evidence

Prototype in Python (NumPy and scipy): per-arm cell counts drawn from multinomials, 20,000
experiments a design, two-sided 95%. About a second in all.

### 7.1 Non-compliance

Conversion rate 5% for compliers in the control, effect +20% relative (or 0); never-takers convert
at 3%; one-sided (π_a = 0) and two-sided (π_a = 5%, always-takers at the complier rate).

| π_a | π_c | n per arm | AR coverage | Wald coverage | relative coverage | AR unbounded | relative unbounded |
|---|---|---|---|---|---|---|---|
| 0 | 0.5% | 5,000 | 94.9–95.3% | 96.8–97.0% | 95.3–95.7% | 0 | 95% |
| 0 | 2% | 50,000 | 94.9–95.1% | 94.9–95.1% | 97.3–97.4% | 0 | 85% |
| 0 | 10% | 50,000 | 95.0–95.2% | 95.0–95.2% | 95.2–95.5% | 0 | 0.2–0.3% |
| 0 | 50% | 5,000 and 50,000 | 94.8–95.0% | 94.8–95.0% | 94.8–95.0% | 0 | 0 |
| 5% | 0.5% | 5,000 | 98.9–99.0% | 99.3–99.4% | 96.3–96.5% | 79–80% | 95% |
| 5% | 0.5% | 50,000 | 95.3% | 98.1–98.2% | 96.3–96.4% | 5.6–5.7% | 94% |

(The table gives the range over effect 0 and +20%; full output in the prototype.)

With strong selection (always-takers convert at 30%, never-takers at 1%, compliers at 5%):

| π_a | π_c | n per arm | AR coverage | Wald coverage | AR unbounded | mean first-stage F |
|---|---|---|---|---|---|---|
| 5% | 0.5% | 5,000 | 98.6% | 98.0% | 80% | 2.3 |
| 5% | 1% | 50,000 | 94.8% | 95.6% | 0 | 49 |
| 20% | 0.5% | 50,000 | 97.3% | 96.8% | 50% | 4.9 |
| 20% | 1% | 50,000 | 95.1% | 95.9% | 2.3% | 16 |
| 20% | 2% | 5,000 | 96.8% | 96.4% | 31% | 7.0 |

Reading: in these binary designs neither interval undercovers; the inverted set's guarantee
does not depend on the first stage, and it is unbounded where the data cannot locate τ. Wald's
interval is always bounded, so it reports a finite range where the data carry almost no
information (F ≈ 2), and its decision on τ = 0 disagrees with the ITT test in 3.5–4.0% of null
experiments with a weak first stage (0.1–0.4% with a strong one). The inverted set's decision
matches the ITT test by construction; reported as the whole line when unbounded (as
`fieller_interval` does), it disagrees in 0.15–1.9% with a weak first stage, all of them
unbounded sets that are really two rays excluding 0.

### 7.2 Triggered analysis

Trigger rate r in both arms; triggered users convert at 8% (control), untriggered at 4%; effect
+10% relative on triggered users (or 0).

| r | n per arm | coverage, formula (1) | coverage, mean of Y·W | coverage, all-up ITT | SE (1) / SE ITT | SE Y·W / SE ITT | relative coverage | imbalance check at 1% |
|---|---|---|---|---|---|---|---|---|
| 2% | 20,000–200,000 | 95.0–95.3% | 94.9–95.4% | 94.8–95.1% | 0.19–0.20 | 0.20–0.21 | 95.0–95.3% | 0.89–1.07% |
| 20% | 20,000–200,000 | 94.8–95.4% | 94.9–95.2% | 94.9–95.1% | 0.57–0.58 | 0.59–0.60 | 94.8–95.4% | 0.95–1.17% |
| 60% | 20,000–200,000 | 94.9–95.1% | 94.9–95.1% | 94.9–95.0% | 0.86 | 0.87–0.88 | 94.8–95.1% | 0.95–1.11% |

A trigger the treatment moves (r₀ = 20%, r₁ = 21%, the extra triggered users convert at the
untriggered rate, nobody's outcome changed): the imbalance check fires in 46% (20,000 an arm)
and 100% (200,000) of experiments; the triggered test rejects in 6.1% and 17.4%; the all-up ITT
test in 4.9%.

## 8. Edge cases

- **No exposed users in the challenger, or Δ_W = 0:** no CACE; the result says why. The ITT
  result stands.
- **Exposed users in the control** (two-sided non-compliance: a holdout that leaks): allowed;
  monotonicity is then an assumption the data cannot check, stated in the result's docstring.
  **Δ_W < 0** (the control more exposed than the challenger) is refused: it contradicts the
  design.
- **Complier means outside the outcome's range** (a negative estimated complier conversion rate)
  are possible in small samples and hint at a violated exclusion restriction (Imbens 2014, §5.2:
  the ITT effect on a binary outcome is bounded by the ITT effect on exposure). Reported as
  estimated; no flag in the first version (decision 6).
- **Trigger counts larger than the assigned counts**, or triggered conversions larger than all
  conversions: refused.
- **No triggered users in an arm:** refused, as an empty arm is now.
- **Ratio metrics** (§4.4): out of scope for dilution; the triggered effect itself is still
  reported.
- **Sequential, group-sequential and Bayesian primaries:** the CACE interval and the dilution
  variance are fixed-horizon, large-sample constructions; see decision 7.

## 9. Output and API

A sketch to settle with the decisions:

```text
C2.4
analyze(..., exposure=Exposure(exposed=[...], exposed_conversions=[...]))
  exposed: users per arm who received the change (0 in the control when one-sided)
  exposed_conversions: their conversions
AnalysisResult.complier_effect: ComplierEffect
  effects: one per challenger: estimate (τ̂, absolute), ci (inverted set; (-inf, inf) when
    unbounded), ci_relative, exposure_rate (Δ_W), first_stage_f, p_value (the ITT test's),
    alpha_side
  one_sided: bool
RiskFlag.WEAK_INSTRUMENT ("weak_instrument", diagnostic) when a set is unbounded
AnalysisPlan.exposure (declared, so an exposure analysis added later is flagged post hoc)

C2.5
analyze(variants, triggered_visitors, triggered_conversions, ...,
        dilution=Dilution(visitors=[...all assigned...], conversions=[...all...]))
  the primary analysis runs on the triggered counts; the SRM check on the assigned counts
AnalysisResult.dilution: DilutedEffect
  effects: per challenger: estimate, ci, ci_relative (site-wide), trigger_rate (pooled)
  complement: the comparison on the untriggered users (p-value, estimate)
  imbalance: chi-square statistic and p-value of §4.2
RiskFlag.TRIGGER_IMBALANCE ("trigger_imbalance", gating)
RiskFlag.TRIGGER_COMPLEMENT_EFFECT ("trigger_complement_effect", diagnostic)
```

## 10. Validation

- **Oracle (R, base):** two-stage least squares written out with `lm` (first stage, reduced form)
  and the heteroskedasticity-robust (HC0) sandwich by hand, which in the just-identified binary
  case equals the Wald estimator and its delta-method variance; the inverted set by `polyroot`
  on the quadratic of §3.3; complier means of §3.4 from R's own cell counts; the diluted effect
  and its variance written out; the chi-square test of §4.2 by `chisq.test(correct = FALSE)`.
  A new notebook (27). The r_validation README's planned-checks table names further packages for
  this item.
- **Hand-computed cases:** a 2×2×2 table worked by hand for τ̂, Δ_W, the complier means and the
  inverted set; Deng & Hu's toy example (Appendix) for the mean of Y·W difference
  (0.271 − 0.313 = −0.042).
- **Calibration** (modules `test_compliance_rates`, `test_trigger_rates`): coverage of the CACE
  set and of the relative interval over the designs of §7.1; coverage of the diluted effect,
  size of the imbalance check and of the complement test over §7.2; each module timed on one
  design first.
- **Property tests:** τ̂ = ITT / Δ_W; full compliance (Δ_W = 1) gives τ̂ = ITT and the ITT
  interval's ends; the set excludes 0 iff the unpooled ITT test rejects; scaling the trigger rate
  to 1 makes the diluted effect the triggered effect.

## 11. Sources

- **Imbens & Angrist (1994)**, *Identification and estimation of local average treatment effects*,
  Econometrica 62. Paywalled; tier 2, checked via the two open sources below; equation numbers of
  the original not verified.
- **Angrist, Imbens & Rubin (1996)**, *Identification of causal effects using instrumental
  variables*, JASA 91. Paywalled; tier 2, as above.
- **Imbens (2014)**, *Instrumental variables: an econometrician's perspective*, Statistical
  Science 29(3); arXiv:1410.0163 v1. Open. Used: §4.2 (eq. (4.1) and the exclusion,
  monotonicity and relevance displays), §4.4 (compliance types and shares), §4.5 (eqs. (4.3) and
  (4.4)), §5.2 (the testable bound), §5.3 (one-sided non-compliance), §7.5 (the Anderson–Rubin
  statistic and its inversion).
- **arXiv:2311.17476 v1**, *Inference of sample complier average causal effects in completely
  randomized experiments* (2023). Open. Read in part (sections 1 to 4.2 of the HTML version).
  Used: §2 (setup and assumptions, credited to Angrist, Imbens & Rubin 1996), eqs. (1)–(2) (the
  estimand and the Wald estimator), §3.1 (delta method), eqs. (4), (7), (8) (variance of the
  adjusted outcome and the interval), §3.2.1 (the inverted set and its four shapes).
- **Deng & Hu (2015)**, *Diluted treatment effect estimation for trigger analysis in online
  controlled experiments*, WSDM (author's copy). Open; tier 1, read in full. Used: §2 (triggering
  and counterfactual logging), formula (1), §3.2 (additive metrics), §3.3 formula (3) (ratio
  metrics), §3.4 and §5.4 (the complement check), §4.4 (dilution as variance reduction), the
  Appendix toy example.
- **Staiger & Stock (1997)** and **Stock & Yogo (2005)**, *Testing for weak instruments in linear
  IV regression*. Stock & Yogo is an open working paper (NBER t0284), but no copy could be read
  for this note (the hosts refused automated access). Cited only for the F > 10 rule of thumb,
  which no decision rests on (§3.5).
- **Andrews, Stock & Sun (2019)**, *Weak instruments in instrumental variables regression:
  theory and practice*, Annual Review of Economics 11. Not read (host refused access); listed
  as further reading on robust first-stage statistics.
- Not used: **Baiocchi, Cheng & Small (2014)**, Statistics in Medicine (open on PubMed Central;
  could not be read).

## 12. Decisions

Made 2026-12-27: the lead option in each. Each states what was chosen and why, then the
alternatives.

1. **One note, two PRs:** C2.4 first (the exposure input and CACE), then C2.5 (trigger and
   dilution), which reuses C2.4's input validation and Fieller plumbing. Alternative: C2.5
   first, as the more common setup in online experiments.
2. **The CACE is an estimate attached to the ITT result, not a new test** (§3.2): p-value = the
   primary's; the primary's decision, recommendation and gate unchanged. Alternative: a
   separate Wald test of τ = 0, which disagrees with the ITT test in 3.5–4.0% of null experiments
   with a weak first stage (§7.1).
3. **Interval: the inverted (Anderson–Rubin) set via `fieller_interval`**, reported as
   (−∞, ∞) when unbounded, with the Wald standard error as a field for reference. Alternatives:
   - report the exact shape (two rays when it excludes 0), a new interval type;
   - the Wald interval as the main one (always bounded; wrong where the first stage is weak).
4. **Weak first stage: `weak_instrument` (diagnostic) exactly when the set is unbounded**
   (F ≤ z²), and F reported. Alternative: also flag F < 10, once Stock & Yogo or Staiger & Stock
   can be read and the threshold checked at its source.
5. **Relative effect among the exposed** via the complier means and Fieller (§3.4), flagged
   `relative_interval_unbounded` when unbounded, as C1.5 does. Alternative: absolute only.
6. **No check of the exclusion restriction** in the first version (§8). Alternative: a diagnostic
   flag when an estimated complier mean leaves the outcome's range.
7. **Methods: fixed-horizon primaries only** (`fixed`, `exact`); sequential, group-sequential and
   Bayesian primaries with `exposure` or `dilution` are refused. Alternatives:
   - attach to sequential results at the last look without anytime validity, flagged;
   - a Bayesian CACE from the Dirichlet posterior over the cells (a later item).
8. **C2.5: the primary runs on the triggered counts**, with the all-up counts in `dilution`
   (§9); the triggered effect gets the method's own test and recommendation. Alternative: the
   all-up result stays primary and the triggered analysis is attached, which gives up the power
   that is the point of triggering.
9. **`trigger_imbalance` is gating**, tested by the chi-square test of independence at the SRM
   level 0.01 (§4.2). Alternative: diagnostic, as `segment_srm_detected` is.
10. **Diluted effect by formula (1) with the delta-method variance** (§4.4). Alternative: the
    difference of the per-user Y·W, which needs no pooling but is 2–4% wider in the prototype.
11. **The trigger-complement test is reported, flagged `trigger_complement_effect` (diagnostic)
    when it rejects at the primary's per-comparison level.** Alternative: reported without a flag.
12. **Conversion metrics first**; continuous metrics (§3.7) take the same formulas from per-cell
    sums in a follow-up. Alternative: both in C2.4.
13. **Planned:** `AnalysisPlan` gains `exposure` and `trigger` (whether each is part of the
    analysis), so adding either after the data is a deviation (`metric_added_post_hoc`'s
    sibling, `options_changed`). Alternative: no plan fields.

## 13. Settled during implementation

### 13.1 C2.4

- **API.** `analyze(..., exposure=Exposure(exposed=[...], exposed_conversions=[...]))` fills
  `AnalysisResult.complier_effect` (`ComplierEffect`: `one_sided` and one `ComplierEstimate` per
  challenger). The estimate's fields: `estimate`, `ci`, `ci_bounded`, `wald_se`,
  `estimate_relative`, `ci_relative`, `ci_relative_bounded`, `complier_share` (Δ_W),
  `complier_rate_control` and `complier_rate_variant` (the compliers' rates of §3.4),
  `first_stage_f`, `p_value` (the comparison's) and `alpha_side`. `AnalysisPlan.exposure`
  (true when planned, pruned when unset so old plans keep their hash); an exposure analysis the
  plan does not declare is a deviation flagged `options_changed`. New diagnostic flag
  `weak_instrument`; the relative interval reuses `relative_interval_unbounded`.
- **Module** `foe/analysis/exposure.py`. The intervals call `foe.stats.ratio.fieller_interval`
  twice: on (Δ_Y, Δ_W) for the absolute effect and on the compliers' totals for the relative
  one. Variances with n in the denominator, so the estimate and `wald_se` equal two-stage least
  squares with the HC0 sandwich (to 10⁻¹⁰ in the unit tests, on unit-level rows in NumPy).
- **One-sided tests.** For `greater` the interval is (L, ∞), for `less` (−∞, U), with L and U
  the ends of the two-sided set at the one-sided critical value, as the comparisons report
  theirs.
- **A challenger less exposed than the control is not refused** (§8 said it would be). With a
  weak first stage and always-takers it happens by chance under a valid design (the calibration
  draws it at a 0.5% complier share and 5,000 users an arm). The estimate is then still defined;
  the set is unbounded and flagged.
- **Equal exposure rates:** `estimate`, `wald_se` and the complier rates are None, `first_stage_f`
  is 0 and the sets are unbounded.
- **The method is checked before the analysis runs**, so a sequential, group-sequential or
  Bayesian call with `exposure` is refused without running.
- **Calibration module** `tests/calibration/test_compliance_rates.py`: `analyze` end to end on
  24 designs (§7.1's one-sided and two-sided designs and four with strong selection), 4,000
  experiments a design, about 25 s on 8 processes. Non-coverage of the absolute interval
  1.0–6.05% and of the relative one 1.05–5.8% (gate 5% + 4 MC SE); the largest, 6.05% at a 10%
  complier share and 50,000 users an arm, is 5.04% on 40,000 new experiments. Reference rows: the
  Wald interval's non-coverage 1.3–6.0%; unbounded sets up to 80% of experiments, relative ones
  up to 96%.
- **R notebook 27**: 1,800 checks in base R, about 2 s (§10): two-stage least squares written
  out with its HC0 sandwich, the first stage and reduced form by `lm`, the inverted sets by
  `polyroot` with variances from unit-level rows, Dunnett's level computed in R. The
  hand-computed case of §10 is a unit test.

### 13.2 C2.5

- **API.** The triggered users' counts go in as `visitors` and `conversions`, and
  `analyze(..., dilution=Dilution(visitors=[...], conversions=[...]))` takes every assigned
  user per arm. It fills `AnalysisResult.dilution` (`DilutedEffect`): `trigger_rates` per arm,
  `imbalance_statistic`, `imbalance_p_value`, `imbalance_alpha` (0.01), and one
  `DilutedEstimate` per challenger. The estimate's fields: `trigger_rate` (pooled over the pair),
  `triggered_effect` (Δ_Tr), `estimate`, `se`, `ci`, `estimate_relative`, `ci_relative`,
  `ci_relative_bounded`, `alpha_side`, `complement_effect` and `complement_p_value`.
  `AnalysisPlan.trigger` is pruned when unset, as `exposure` is, so old plans keep their hash. A
  triggered analysis the plan does not declare is flagged `options_changed`. The flags are new
  gating `trigger_imbalance` and diagnostic `trigger_complement_effect`. The relative interval
  reuses `relative_interval_unbounded`.
- **Module** `foe/analysis/trigger.py`, attached after the exposure step. It refuses assigned
  counts that cannot hold the triggered ones: a different number of arms, more triggered users
  or conversions than assigned, or more untriggered conversions than untriggered users. Only
  with the `fixed` and `exact` methods, checked before the analysis runs (decision 7).
- **The SRM check runs on the assigned counts** when `dilution` is given. The triggered counts
  carry the trigger's own variation, which the imbalance check tests instead (§4.2).
  `check_plan` still compares the triggered total with `planned_visitors`, so a triggered
  plan's planned visitors count triggered users.
- **r is pooled over the pair**, the control and that challenger, so with several challengers
  each estimate depends on its own two arms only, as the comparisons do. Var(r̂) uses
  n₀ + n_i. The imbalance check runs over all arms, with k degrees of freedom; a cell with an
  expected count of 0 (nobody triggered, or everyone) adds nothing.
- **The covariance of the relative interval** is Cov(Δ_overall, ȳ₀) ≈ −r̂ · y_T0(1 − y_T0)/n₀.
  It comes from the control's triggered users, who appear in both Δ_Tr and the control's all-up
  rate ȳ₀. It leaves out the covariance through r̂, which is of order Δ_Tr and vanishes under the
  null. The calibration below covers it. `estimate_relative` is None when the control has no
  conversions.
- **The complement test is two-sided whatever the alternative.** It is the skewness-corrected
  score test that the `fixed` method uses, run on the untriggered users, flagged when p is below the
  primary's per-comparison level (decision 11). An effect on untriggered users in either
  direction breaks the dilution. It is None when an arm has no untriggered users.
- **One-sided tests.** For `greater`, `ci` is (L, ∞) and `ci_relative` (L, ∞); for `less`, they
  are (−∞, U). L and U are the ends of the two-sided interval at the one-sided critical value,
  as in C2.4.
- **Calibration module** `tests/calibration/test_trigger_rates.py`: `analyze` end to end on
  12 designs plus 2 with a shifted trigger. The designs cross a trigger rate of 2%, 20% or 60%,
  20,000 or 200,000 users an arm, and a lift of 0 or 10%. Each design runs 4,000 experiments;
  the module takes about 13 s on 8 processes. Gated results:

  | Claim | Range | Gate |
  |---|---|---|
  | Non-coverage, absolute interval | 4.20–5.90% | 5% + 4 MC SE |
  | Non-coverage, relative interval | 4.20–5.87% | 5% + 4 MC SE |
  | Imbalance check's size | 0.83–1.25% | its level, 1% |
  | Complement test's size | 4.15–6.10% | 5% + 4 MC SE |

  The highest cells were rerun on 40,000 new experiments: 6.10% fell to 4.86%, and 5.90% to
  5.01%.

  Reference rows:
  - The site-wide standard error over the all-up one is 0.19–0.20 at a 2% trigger rate,
    0.57–0.58 at 20% and 0.86 at 60%.
  - With 1 point more triggering and no effect on anyone's outcome (§4.1), the imbalance check
    rejects in 45% of experiments (20,000 users an arm) and 100% (200,000). The triggered test
    then rejects in 5.65% and 17.5%, the bias the gate guards against (§7.2's 6.1% and 17.4%).
- **R notebook 28**: 2,057 checks in base R, about 1 s, on 60 random experiments with 1 to 3
  challengers (§10). Each piece is written out:
  - the estimate and its delta-method variance;
  - the Fieller quadratic, solved by `polyroot`;
  - `chisq.test(correct = FALSE)` for the imbalance check, and `chisq.test` on the assigned
    users for the SRM check;
  - the corrected score test, solved by `polyroot`;
  - Dunnett's level, computed in R.

  Seventeen experiments raise `trigger_imbalance`, each with the gated recommendation, and two
  raise `trigger_complement_effect`. The unit tests check a hand-computed case: with 2,000
  triggered users an arm and 10,000 assigned, the site-wide estimate 0.004 equals the all-up
  difference.
