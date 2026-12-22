# Posterior draws when the lift prior and the data conflict (roadmap item C1.20)

Status: **implemented 2026-12-22**; decisions in §10. Settled during implementation: the
combinations are built one challenger at a time, refitted by Newton at each stage and pruned by
posterior mass before the next (a beam), so the 256 cap holds while they are built; the mixture
needs every arm's Beta posterior to have b > 1 (a proper mode on the log rate), and otherwise the
engine keeps today's draws; the reference quadrature had to work in log space with windows
centred on the product of prior and likelihood, because windows set from each factor alone can
miss the mass (found by the new calibration module, where the engine was right); the conflict
module `test_lift_prior_conflict` passes (54 cells, 1,080 experiments against exact quadrature,
largest error 3.2 standard errors, none beyond 4), and the C1.16 modules pass with the screen
check gated in every cell (no unflagged report below the screen; the share wrong of reports of
0.95 or more moved within Monte Carlo error) and now take about 2.5 minutes each; R notebook 22
re-run with a part D for conflict, 145 checks (largest gap 3.4 standard errors under conflict);
a hand-built flat mixture of 22 scales with four or five arms keeps few effective draws (8,343
after the top-up to a million draws with four arms, 373 with five, 19–24 s) and is flagged, a
limit stated in the risk-flags guide.

The Bayesian engine draws each arm's conversion rate from its Beta posterior and weights the draws
by the lift prior (C1.15, [Bayesian priors](bayesian-priors.md) §3.3). That works while the lift
prior is wide next to the data. A prior fitted to past experiments with `estimate_lift_prior`
(C1.16, [lift prior from past experiments](lift-prior-history.md)) can be very narrow: fitted on
experiments whose true lifts were about ±2%, it puts nearly all its weight on scales of 0.001 to
0.01 on the log lift. A new experiment whose effect lies far outside that leaves almost no draw
with weight, and the reported probabilities are then not the posterior under the prior. C1.16
added the flag `low_effective_sample_size` and a draw top-up; neither repairs the estimate.

This note replaces the proposal under a `MixtureLiftPrior` by a Gaussian mixture centred where the
posterior is, mixed with the Beta posteriors as a defensive component, and measures it against
exact posterior probabilities.

## 1. What is wrong today

Two arms, a prior fitted to 10 past experiments from a world of true log lifts N(0, 0.02), a new
experiment at 50,000 visitors an arm with 1,500 control and 1,926 challenger conversions (a 28%
lift). The posterior probability that the challenger beats the control under that prior is 0.587
(exact, §5). The engine reports 1.000 with a Monte Carlo standard error of 0.000: two of its
100,000 draws carry the weight. With the challenger at 224 against 150 conversions of 5,000, the
exact value is 0.515 and the engine reports 0.000.

The C1.16 calibration found such cases rare among experiments drawn from the prior's own world,
because effects far outside the prior are rare there. They are not rare when the world is wider
than the history suggests (a short history, a new kind of change), and three or four arms make
them worse: one weight is shared by every challenger, so one challenger in conflict starves the
others (§5.2).

## 2. Target and proposal

Write θ₀ = log p₀ for the control's rate and ℓᵢ = log pᵢ − log p₀ for challenger i's log lift,
z = (θ₀, ℓ₁, …, ℓₘ). The engine's posterior, in z, is

  π(z) ∝ ∏ₖ Beta(pₖ; aₖ, bₖ) · ∏ₖ pₖ · ∏ᵢ g(ℓᵢ),

with aₖ, bₖ each arm's posterior parameters (C1.15), ∏ₖ pₖ the Jacobian of z ↦ p, and
g(ℓ) = Σⱼ wⱼ N(ℓ; 0, σⱼ²) the lift prior. Today's proposal is the first two factors, p(z), so the
importance weight is ∏ᵢ g(ℓᵢ). It fails when π is far from p.

**Laplace components.** For each combination J = (j₁, …, jₘ) of prior components, the posterior
restricted to J,

  π_J(z) ∝ ∏ₖ Beta(pₖ; aₖ, bₖ) · ∏ₖ pₖ · ∏ᵢ wⱼᵢ N(ℓᵢ; 0, σⱼᵢ²),

is smooth and unimodal in z. Newton's method finds its mode ẑ_J (the gradient and Hessian of
log Beta in θ are closed form); the Gaussian N(ẑ_J, H_J⁻¹), with H_J the negative Hessian at the
mode, approximates it (Owen 2013, §9.7). Its mass is approximated by the Laplace value

  m_J = π_J(ẑ_J) · (2π)^{(m+1)/2} |H_J|^{−1/2},

and the mixture q_L = Σ_J (m_J / Σ m) N(ẑ_J, H_J⁻¹) approximates π.

**Defensive mixture.** The proposal is q = δ p + (1 − δ) q_L: a share δ of the draws comes from the
Beta posteriors as today. The weight π/q is then at most ∏ᵢ g(ℓᵢ)/δ, bounded by
(maxₗ g)^m / δ, and the self-normalised estimate's variance is at most 1/δ times today's
(Owen 2013, §9.11, eq. (9.23) and Theorem 9.5, after Hesterberg 1995). Each draw's density uses the
whole mixture in the denominator, not the component that produced it (§9.12, eq. (9.22)). The
probabilities, the uplifts and the monetary projection keep one weight vector, as today.

## 3. Candidates

| | Proposal | Result (§5) |
|---|---|---|
| A | Today: Beta posteriors, weights g; top-up to 10× the draws | errors up to 0.69; 26% of cases below 1,000 effective draws |
| B | Control from its Beta posterior; each log lift from the prior's components times a normal approximation to its likelihood, given the control (C1.16 decision 6, alternative) | right under moderate conflict; fails under strong conflict, because the posterior then pulls the control's rate into its own tail (effective sample size 2–5) |
| C | Joint Gaussian per component combination from a normal approximation to each arm's log rate (no Newton step), defensive δ = 0.1 | errors up to 0.014; effective sample size low (2–368) when the effect lies far outside the prior, where the normal approximation of the Beta tail is poor |
| D | As C, with each component's mode and curvature found exactly (Laplace) | errors up to 0.0035, effective sample size 89,000 or more of 100,000 everywhere |

Pruning prior components by their prior weight (keeping only weights above 10⁻¹⁰ of the largest)
broke C: under strong conflict a component with prior weight 2 · 10⁻¹² carries much of the
posterior. Combinations are kept by their posterior mass m_J instead.

## 4. Edge cases

- **One arm or no lift prior:** unchanged (no weights).
- **A normal `LiftPrior`** is a one-component mixture; it keeps today's draws (decision 3).
- **Zero conversions, or all conversions:** the Beta density in θ stays log-concave and Newton
  converges; the step is damped to keep every pₖ below 1. A draw with some pₖ ≥ 1 has weight 0.
- **Prior components with weight 0** are dropped; every positive weight is kept.
- **Many components and many arms:** a mixture with c active components and m challengers has
  cᵐ combinations. Fitted priors keep at most 125 after the posterior-mass cut (4 arms, §5.4); a
  hand-built mixture with all 22 scales active and 4 arms keeps thousands (decision 4).
- **Order of the arms:** one joint proposal ties the challengers' draws together, which would make
  results depend on the order of the challengers. Decision 6.

## 5. Evidence

Prototype (scratchpad, not durable): candidates A–D against exact posterior probabilities. The
exact P(ℓᵢ > 0) integrates θ₀ on a grid of 1,200–1,500 points over ±14 standard deviations of
both arms' log rates (the control's rate moves into its tail under conflict), and each
challenger's lift per prior component on 1,201 points over ±12–14 of the component's and the
likelihood's spread; three and four arms multiply the challengers' lift integrals at each θ₀. A
first reference on the control's Beta quantiles missed the conflict region by up to 0.09 and was
replaced. 100,000 draws a run.

### 5.1 Two arms (414 cases)

Priors fitted to 10, 30 and 100 past experiments (three histories each) from worlds N(0, 0.02),
N(0, 0.05) and 0.02 · t with 2.3 degrees of freedom; new experiments at 500 visitors an arm (10%
base rate), 5,000 and 50,000 (3%), with a lift drawn from the world (agreement) or fixed at 0.1,
0.3 and 0.6 on the log scale (conflict); plus the normal presets' scales 0.1 and 1.0 at lifts 0 to
1.0.

| Candidate | Largest error | Beyond 4 standard errors | Within 2 | Below 1,000 effective draws | Time a call |
|---|---|---|---|---|---|
| A (today, with top-up) | 0.685 | 8.2% | 87.0% | 25.6% | up to 1.06 s |
| C, δ = 0.1 | 0.014 | 0.2% | 97.3% | 2.7% | up to 0.24 s |
| D, δ = 0.1 | 0.0035 | 0 | 95.4% | 0 (smallest 89,441; median 93,219) | up to 0.25 s |

A's errors sit in the conflict cases: in the N(0, 0.02) world 19–22% of them miss by more than 4
standard errors, and the standard error reported with them is 0 or far too small. Where prior and
data agree, A and D agree within Monte Carlo error.

### 5.2 Three and four arms (20 cases)

Priors fitted on 10, 30 and 100 past experiments; lifts (0, 0.02), (0.3, 0), (0.1, 0.2, −0.1),
(0.6, 0.3) and (0.4, 0.4, 0) at 500–50,000 visitors an arm. D: every challenger within 2.0
standard errors of the exact value, effective sample size 89,700–95,100, 0.07–1.28 s. A: effective
sample size 4 or less in 12 of the 20 cases, with reports such as (0, 1, 0) where the exact values are
(0.51, 0.52, 0.48), and (1.00, 0.99) for (1.00, 0.47).

### 5.3 The defensive share

The weight bound and the variance bound scale with 1/δ; the draws from q_L scale with 1 − δ, so
D's effective sample size stays near (1 − δ) · n when q_L is good (89,000–99,000 at δ = 0.1). On C,
δ = 0.05, 0.1 and 0.2 gave largest errors of 0.014, 0.014 and 0.008, and the median effective
sample size fell by 3–11% from one share to the next. The defensive draws matter only where q_L misses part of the posterior, which
did not happen with D in these cases.

### 5.4 Combinations and runtime

Combinations with posterior mass m_J below 10⁻¹² of the total are dropped. Fitted priors kept 1–15
combinations with two arms and up to 125 with four. The cost is about linear in the combinations
kept (each draw's proposal density sums over them):

| Prior | Arms | Combinations kept | Effective sample size | Time |
|---|---|---|---|---|
| fitted (K = 30) | 4 | 95–102 | 89,000–90,000 | 0.65 s |
| all 22 scales, equal weights | 2 | 22 | 96,000–98,500 | 0.2 s |
| all 22 scales | 3 | 484 | 93,000–97,000 | 4.0 s |
| all 22 scales | 4, capped at 64 | 64 | 8–17,000 | 0.6 s |
| all 22 scales | 4, capped at 256 | 256 | 9–23,000 | 1.6 s |

A cap keeps the call fast and the estimate unbiased (the defensive component covers what the cap
drops), at the price of effective sample size for hand-built mixtures with many active scales and
three or more challengers. The flag then says so.

### 5.5 Normal priors

Under the wide preset (scale 1.0) A and D agree to 0.001–0.003, effective sample sizes near
100,000. Under the narrow preset (0.1) with conflicting data A's largest error is 0.008 and 31% of
those cases fall below 1,000 effective draws (flagged); D's largest error is 0.003.

## 6. Limits

- **The prior is still the prior.** D computes the posterior under the prior faithfully; when the
  prior is wrong (a short history, a different kind of change), the posterior is wrong too. In
  the first example of §1 the exact answer, 0.587, says the prior strongly doubts a 28% lift that
  the data show clearly; reading the data alone (a frequentist interval) next to it remains the
  advice of the C1.16 limits.
- **Hand-built mixtures with many active scales and three or more challengers** can fall below
  1,000 effective draws under the cap (§5.4); they are flagged.
- **Monte Carlo error** remains; reported with every probability, as today.

## 7. Output

No field changes. Under a `MixtureLiftPrior` (decision 3) the probabilities,
uplift distributions and monetary projections move to the posterior under the prior, within their
reported Monte Carlo error where today's draws already held, and by up to 0.69 where they did not.
`low_effective_sample_size` keeps its meaning and threshold and should almost never appear with a
fitted prior (0 of 434 cases in §5). Seeded results under a `MixtureLiftPrior` differ from C1.16's;
C1.16 is not yet released.

## 8. Validation

- **Unit tests:** the proposal against the exact two-arm probability on a fixed set of conflict
  and agreement cases (within 4 Monte Carlo standard errors); the weight bound; invariance to the
  order of the challengers and their labels; seeds reproduce; a normal prior's draws unchanged
  (decision 3).
- **Calibration:** the C1.16 modules rerun, with the screen check (no unflagged report the screen
  left out) gated in every cell, not only the gate cells; a new reference block of conflict
  experiments (effects far outside the fitted prior) with the exact two-arm probability as truth,
  gated on the error within 4 standard errors.
- **R oracle:** notebook 22 re-run, plus conflict cases checked against R's own grid posterior;
  notebook 19 unchanged (decision 3; it uses the default normal prior).

## 9. Sources

- **Owen (2013)**, *Monte Carlo theory, methods and examples*, chapter 9, *Importance sampling*.
  Tier 1, open (author's site). Used: §9.2 eq. (9.9) (variance of the self-normalised estimate),
  §9.3 eq. (9.13) (effective sample size), §9.7 (a Gaussian at the posterior mode with the inverse
  Hessian as the proposal), §9.11 eq. (9.23) and Theorem 9.5 (defensive mixtures: the likelihood
  ratio bounded by 1/δ, the self-normalised variance by 1/δ times the nominal one, after
  Hesterberg 1995), §9.12 eq. (9.22) (the mixture density in the denominator).
- **Hesterberg (1995)**, *Weighted average importance sampling and defensive mixture
  distributions*, Technometrics. Tier 2 (paywalled), used through Owen's statement of its result.

## 10. Decisions

Each decision states what was chosen and why; the alternatives follow.

1. **Proposal: D**, a Laplace mixture over the prior's component combinations with a defensive
   share of the Beta posteriors (§2, §5.1–5.2). Alternatives: C (no Newton step; fails when the
   effect lies far outside the prior); B (control from its posterior; fails under strong
   conflict).
2. **Defensive share δ = 0.1**: weights at most (max g)^m / 10, effective sample size near 90% of
   the draws. Alternatives: 0.05 (more effective draws, a looser bound); 0.2.
3. **Scope: `MixtureLiftPrior` only.** The normal priors keep today's draws exactly, so no released
   result moves; their conflict errors were at most 0.008 and flagged (§5.5). Alternative: every
   lift prior, one sampler for all (a `changed` fragment; seeded results under the default prior
   move within Monte Carlo error; the C1.15 and C1.7 calibration and notebooks 03, 15, 18 and 19
   rerun).
4. **Combinations: every component with positive weight, combinations kept by posterior mass
   (above 10⁻¹² of the total), at most 256.** Fitted priors stay well below the cap (125 at most
   with four arms). Alternatives: a cap of 64 (faster for hand-built mixtures, fewer effective
   draws); no cap (seconds to minutes for hand-built mixtures with four or more arms).
5. **Top-up and flag unchanged**: batches up to 10× `n_samples` while a standard error of
   `prob_beat_control` exceeds 0.005, and `low_effective_sample_size` below 1,000. With D the
   top-up runs only for small `n_samples` (below about 11,000 draws at p = 0.5). Alternatives: drop
   the top-up; raise the flag's threshold.
6. **Order: the sampler runs on the challengers sorted by their data** (visitors, conversions, then
   the count of earlier identical arms, as in the C1.4 streams), with one stream seeded from the
   call's seed and those keys; results map back to the caller's order. A result then depends only
   on the data, as today (C1.4, [property tests](../design/property-tests.md) §5); arms with
   identical data swap their results when swapped, as today. Alternative: per-arm streams for the
   Gaussian coordinates and a shared stream for the combination (not exactly invariant).
7. **Validation as in §8.** Alternative: gate only the screen check, without the conflict block.
8. **Release: extend the C1.16 `added` fragment** (C1.16 is unreleased, so no released behaviour
   changes) **in the minor release after stage 3.** Alternative: a separate `changed` fragment.
