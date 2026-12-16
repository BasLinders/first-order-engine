# Bayesian engine: a prior on the lift, history split by arm, and the Monte Carlo margin (roadmap item C1.15)

Status: **implemented 2026-12-16**; decisions in §9. Settled during implementation:

- **Where the code lives.** `foe.bayesian.priors` (`BetaPrior`, `LiftPrior`, `History`,
  `DEFAULT_LIFT_PRIOR`, `arm_priors`, `mc_standard_error`, `mc_margin`, `get_lift_prior`),
  moved out of `foe.bayesian.engine`, which re-exports them; `History` and `DEFAULT_LIFT_PRIOR` are
  exported from `foe.bayesian`, `HistorySettings` from `foe.core.models`. `history=` is the last
  parameter of each method, so positional calls keep working.
- **`prior_alphas` and `prior_betas`** of `BayesianResult`, which no route filled before, now give
  each arm's prior, history included.
- **Three challengers.** The lift prior links the challengers through the control's rate, so the
  calibration suite no longer computes the family-wise rate exactly; engine simulation gives about
  11% (calibration note §10.7).
- **Calibration** (§5.6, §7): every cell holds; the module runs in about 2¼ minutes.

The rule this note calls "Strong Winner" (`prob_beat_control` ≥ 0.95) is "Likely better" in the
conclusion texts since C1.7 ([calibrated statements](../design/calibrated-statements.md)); its
threshold and rates are unchanged.

The calibration suite ([design note](../design/calibration-gate.md) §10.4) found two defects in
`BayesianEngine`:

1. **A shared level prior favours the smaller arm.** Every arm gets the same Beta prior, and an
   arm with fewer visitors is pulled further towards that prior's mean. Under the null,
   "Strong Winner" (`prob_beat_control` ≥ 0.95) fires in up to 8.4% of experiments at a nominal 5%
   with the default Beta(1, 1). With an informed prior from `get_informed_beta_prior` whose rate
   has drifted since the history was taken, it fires in 10.4% (drift of a tenth) to 80% (a third).
2. **`mc_margin` under a lift prior.** The Kish effective sample size does not depend on the
   quantity being estimated, so the margin understates the Monte Carlo error when the lift prior's
   weights are correlated with the event. It covers 77% instead of 95% in the worst cell.

This note fixes both with three changes:

- a default prior on the lift, centred at 0;
- an informed prior whose pseudo-observations are split between the arms in proportion to their
  visitors;
- a Monte Carlo standard error per quantity, from the self-normalised importance-sampling variance.

All three change the engine's numbers for default calls. They are released as a fix.

## 1. Audit

### 1.1 What the engine computes

Each arm a gets a Beta(α, β) posterior, Beta(α + xₐ, β + nₐ − xₐ), with the same (α, β) for every
arm. The engine draws 100,000 rates per arm. With a lift prior, each draw is weighted by
∏ᵢ φ((log(pᵢ/p₀) − m)/s) over the challengers, which is self-normalised importance sampling
from the product of the arms' posteriors towards the posterior under the joint prior

    π(p₀, …, p_K) ∝ ∏ₐ Beta(pₐ; α, β) · ∏ᵢ N(log(pᵢ/p₀); m, s²).

Without a lift prior the weights are uniform. The calibration suite computes the rule's null
rate exactly by quadrature over these posteriors (calibration note §10.1).

### 1.2 Why no single Beta prior per arm fixes defect 1

The prior's pull on arm a's posterior mean is (α + β)/(nₐ + α + β), larger for the smaller arm.
A weaker prior pulls less, but the exact null rates (§5.1) show that no Beta prior given to each
arm on its own holds the 5% band. Jeffreys's Beta(½, ½) and Beta(⅓, ⅓) fail as Beta(1, 1) does.
Scaling the default's pseudo-observations to each arm's size fails too (§5.1).

The worst cell, 1% base rate and 200 : 50 visitors, fails for every candidate at 8.4%. The
failure is driven by tables such as 0 conversions of 200 against 1 of 50. Under independent priors
on the arms, the posterior then puts 95% on the challenger being better. Fisher's one-sided p for
that table is 0.2.

The probability needs a prior that ties the arms together: one on the difference between them.
Independent priors on the two rates put much of their mass on large differences.

For an informed prior, no per-arm prior centred at the historical rate h is neutral once the
true rate has moved. Whichever arm is pulled further towards h gains or loses against the other.

## 2. Hypothesis

The rule "Strong Winner" (`prob_beat_control` ≥ 0.95) fires in at most 5% of experiments in
which every arm has the same rate, for every split of visitors, under:

- the default prior;
- an informed prior whose rate differs from the true rate.

The claim is per challenger, as in the calibration note §10.5. `mc_margin` covers the exact
probability in 95% of seeds.

## 3. Method

### 3.1 Default prior on the lift

When the caller passes no lift prior, the engine uses N(0, 1) on t = log(p₁/p₀) for each
challenger. This is the existing "wide" prior, `get_lift_prior(0, "wide")`. The arms keep their
Beta(1, 1) priors, so the joint prior is that of §1.1 with m = 0 and s = 1.

Gronau, Raj K. N. and Wagenmakers (§3.1, eq. (1); §3.3) give a model with the same structure for
the two-arm test. It has a normal prior on the grand mean of the log odds, β, and a normal prior
N(0, 1) by default on the log odds ratio ψ. They give two reasons for the prior on ψ:

- it is "zero-centered" so that it "does not favor any of the two options";
- its standard deviation of 1 "assigns mass to a wide range of reasonable log odds ratios"
  without being so uninformative that the results unduly favour H₀.

They note that the resulting dependence between p₁ and p₂ is "generally desirable" (Howard 1998)
and that independent priors on the two rates were critiqued by Howard (1998).

FOE's prior differs from theirs in two ways:

- the contrast is the log ratio, the scale of FOE's lift prior and of `ci_relative`; it is close
  to the log odds ratio at the base rates of web experiments;
- the level is carried by the arms' Beta(1, 1) priors, not by a normal prior on the mean logit.

Both differences keep the engine's conjugate draws and its importance weights as they are. The
calibration cells check this construction directly (§5).

With three challengers the default prior applies to each challenger's lift, as a lift prior does
now (§1.1).

### 3.2 Informed prior split by arm

`get_informed_beta_prior` turns history (rate h, k = weight × historical visitors
pseudo-observations) into Beta(hk + 1, (1 − h)k + 1), which the caller gives to every arm. The
split prior instead gives arm a a share of the k pseudo-observations proportional to its visitors:

    kₐ = k · nₐ / N,   N = Σₐ nₐ,
    arm a's prior: Beta(h·kₐ + 1, (1 − h)·kₐ + 1).

Arm a's posterior mean is then

    (xₐ + 1 + h·kₐ) / (nₐ + 2 + kₐ).

Leaving out the 1s from the flat base, this is

    (1 − λ)·xₐ/nₐ + λ·h,   with λ = kₐ / (nₐ + kₐ) = k / (N + k),

and λ is the same in every arm. Each arm's observed rate moves the same fraction of the way
towards h. Under the null the posterior difference p₁ − p₀ is then centred at (1 − λ) times the
observed difference whatever h is, and drift no longer favours either arm.

The posterior variances shrink by the same factor in each arm. To first order, the posterior's z
statistic is the data's z divided by √(1 + k/N), so the history makes the rule more conservative,
not biased.

This is FOE's construction, derived above. No source states it. In the notation of §3.1, it is a
prior on the level of the arms that is weighted by their precision, which makes that level
orthogonal to the contrast to first order. A level with equal weights, like Gronau et al.'s β,
is not orthogonal to the contrast with unequal arms: an informative prior on it would move the
contrast's posterior.

The default lift prior of §3.1 applies on top of the split prior.

Where the share comes from: the observed visitors nₐ. With a fixed allocation they estimate the
planned shares, and the engine stays stateless. The prior changes slightly from look to look as
the shares fluctuate. This is a decision (§9, decision 4).

### 3.3 Monte Carlo standard error per quantity

For a self-normalised importance-sampling estimate μ̃ = Σ wᵢ f(xᵢ) with normalised weights wᵢ,
Owen (§9.2, eqs. (9.8)–(9.9)) gives the delta-method variance and its estimate:

    Var̂(μ̃) = Σᵢ wᵢ² (f(xᵢ) − μ̃)².

The Kish effective sample size, eq. (9.13), is nₑ = (Σ wᵢ)² / Σ wᵢ². In Owen's words (§9.3) the
weight-based diagnostics "are the same for every function f". `mc_margin(p, ess)` uses
p(1 − p)/nₑ, which equals eq. (9.9) only when the weights are unrelated to f.

Under a lift prior the weight is largest where the challenger wins, so (9.9) is the larger of the
two. With uniform weights wᵢ = 1/n, (9.9) is exactly p̂(1 − p̂)/n, so nothing changes without
weights.

The engine computes eq. (9.9) for:

- `prob_beat_control`: f = 1[pᵢ > p₀];
- `prob_being_best`: f = 1[arm i is the highest].

It reports the square root of each as a Monte Carlo standard error. `mc_margin` multiplies a
standard error by z. The Kish ESS stays in the result as a diagnostic of the weights.

## 4. Edge cases

- **No conversions in an arm.** The Beta draws are positive, so log(p₁/p₀) is finite and the
  default prior's weight is defined. The probabilities stay proper: the lift prior is proper.
- **One arm only.** No challenger and no weights, as now.
- **Default prior and small counts.** With small counts the posterior of t is wide and the
  N(0, 1) weight varies over the draws, so the ESS falls below n_samples. Measured with 100,000
  draws (one seed):

  | Control | Challenger | ESS |
  |---|---|---|
  | 0 of 50 | 0 of 12 | 55,000 |
  | 0 of 50 | 3 of 12 | 21,000 |
  | 2 of 200 | 0 of 50 | 77,000 |
  | 10 of 1,000 | 3 of 250 | 95,000 |
  | 1,000 of 20,000 | 250 of 5,000 | 100,000 |

  The standard error of §3.3 reports the cost.
- **k = 0** (weight 0 or no history): the split prior is Beta(1, 1) in every arm, the default.
- **Equal arms**: the split prior equals today's informed prior with k/2 pseudo-observations per
  arm (two arms). Today's gives k to each.
- **A caller's own informative `beta_prior`** (not from history) is still given to every arm and
  keeps defect 1 when its mean is far from the true rate. The default lift prior reduces the
  effect but does not remove it. This is documented in the docstring and on the risk-flags page
  (decision 5).
- **f constant over the draws** (every draw has the challenger ahead): eq. (9.9) is 0, as the
  Kish form is when p = 1.

## 5. Evidence

All rates are exact, from the calibration suite's quadrature (calibration note §10.1). The band
is 5.62%, one-sided. A cell's rate is the larger of the challenger's and the control's
"Strong Winner" rate (the rule fired for either side), so both directions of the skew count.

### 5.1 Per-arm priors, no lift prior: flat-prior grid

The grid is base rates 1%, 5%, 20%; control visitors 50 to 20,000; challenger : control 1 : 4,
1 : 1, 4 : 1. That is 45 designs.

| Prior on each arm | Cells over the band | Worst | Equal arms, ≥ 1,000 visitors |
|---|---|---|---|
| Beta(1, 1) (now) | 13 | 8.4% (1%, 200 : 50) | 4.8–5.0% |
| Beta(½, ½) (Jeffreys) | 10 | 8.4% (1%, 200 : 50) | 5.0–5.05% |
| Beta(⅓, ⅓) (Kerman 2011) | 13 | 9.4% (1%, 200 : 800) | 5.0–5.3% |
| Beta(1, 1) scaled to each arm's size | 11 | 9.7% (1%, 200 : 800) | 4.8–5.0% |
| Beta(½, ½) scaled to each arm's size | 13 | 12.5% (1%, 200 : 800) | 5.0–5.05% |

### 5.2 With a prior on the lift: the same grid

| Arms | Lift prior N(0, s²) on log(p₁/p₀) | Cells over the band | Worst | Equal arms, 1,000 and 20,000 visitors |
|---|---|---|---|---|
| Beta(1, 1) | s = 1 (§3.1) | 0 | 5.25% (1%, 20,000 : 5,000) | 3.3–5.0% |
| Beta(1, 1) | s = 0.5 | 0 | 5.06% | 1.2–5.0% |
| Beta(½, ½) | s = 1 | 0 | 5.00% | 3.3–5.0% |
| Beta(½, ½) | s = 0.5 | 0 | 4.99% | 1.3–5.0% |

The narrower prior buys little below the band and costs more at small counts. Equal arms at
1,000 visitors and a 1% base rate (10 expected conversions) give 3.3% with s = 1 and 1.2% with
s = 0.5.

### 5.3 Informed prior with drift

History rate 3%. The grid is:

- k = 1,000, 10,000 and 100,000;
- true rate 2%, 2.7%, 3%, 3.3% and 4%;
- control visitors 5,000, 20,000 and 50,000;
- the three splits.

That is 135 designs.

| Prior | Cells over the band | Worst |
|---|---|---|
| Today's: Beta(hk + 1, (1 − h)k + 1) in every arm | 50 | 100% (k 100,000, 2% or 4%) |
| Split by arm (§3.2) | 0 | 5.05% |
| Split by arm, with the default lift prior | 0 | 5.04% |

With k = 100,000 and arms far smaller than k, the split prior fires in close to 0% of null
experiments: the history dominates both arms and pulls both towards h. That is the √(1 + k/N)
of §3.2, and it costs power in the same proportion.

### 5.4 Power of the default lift prior

The table shows "Strong Winner" rates with a true lift and Beta(1, 1) arms.

| Base rate | Lift | Visitors | No lift prior | Default N(0, 1) |
|---|---|---|---|---|
| 5% | +10% | 20,000 : 20,000 | 72.5% | 72.4% |
| 5% | +10% | 20,000 : 5,000 | 42.1% | 42.0% |
| 1% | +30% | 5,000 : 5,000 | 40.6% | 39.5% |
| 1% | +50% | 1,000 : 1,000 | 25.4% | 21.5% |
| 1% | +100% | 500 : 500 | 35.4% | 27.6% |

The cost lies where the counts are small, where the false positives also came from.

### 5.5 Monte Carlo margin

These are the six margin cases of the calibration suite, 2,000 seeds each (band 93.05–96.95%).
Each count is the share of seeds whose interval p̂ ± 1.96·SE covers the exact `prob_beat_control`.

| Case | Kish (now) | Eq. (9.9) |
|---|---|---|
| flat | 95.4% | 95.4% |
| narrow at 0, near the threshold | 92.5% | 95.4% |
| narrow at +10%, against the data | 77.9% | 94.7% |
| narrow at +20%, against the data | 87.1% | 94.9% |
| narrow at 0, 200,000 an arm | 93.2% | 94.4% |
| narrow at +10%, 200,000 an arm | 91.5% | 94.8% |

### 5.6 Runtime

- **Engine:** eq. (9.9) adds one weighted sum per quantity over the draws; the default prior adds
  the weights that a lift prior costs today.
- **Calibration:** the default prior moves the 45 flat designs and the 135 history designs onto
  the two-dimensional quadrature. With the search of the calibration note (§10.7), which bisects
  every eighth control count over the challenger's support and the rest between their neighbours'
  crossings, the module runs in about 2¼ minutes with 8 processes (420 tests). On a smaller
  history grid it took 3¾ minutes before that search and 2 minutes after it, with the same rates
  on every cell.

## 6. Output changes

- **`run_probability_analysis`, `run_monetary_projection` and `simulate_uplift_distributions`:**
  without a lift prior they use the default of §3.1, and the settings echo records it. Every default result's probabilities,
  uplift, loss and conclusion change. The change is small at large counts (§5.4).
- **History:** a split informed prior through the `history=` argument (decision 5). `get_informed_beta_prior`
  stays, with a deprecation warning, until the next major version.
- **`BayesianResult`:** new optional fields `prob_beat_control_mc_se` and `prob_being_best_mc_se`;
  `prior_alphas` and `prior_betas` filled per arm. The monetary projection rows get
  `prob_beat_control_mc_se` and `prob_best_overall_mc_se` (their probability is
  `prob_best_overall`). `effective_sample_size` stays.
- **Settings echo:** `AnalysisSettings.history` (`HistorySettings`), and `lift_prior` is never
  None for a Bayesian result.
- **`mc_margin`:** takes a standard error, `mc_margin(se=…, z=1.96)`. The (p, ess) form stays, with
  a deprecation warning (decision 7).
- **Schemas:** regenerated, additive only. `schema_version` stays "1".
- **Docs:** the "Known issues" paragraphs in the engine, `mc_margin` and `get_informed_beta_prior`
  docstrings, and the risk-flags page.

## 7. Validation

- **Unit tests** (`tests/test_bayesian_priors.py`, `tests/test_bayesian.py`,
  `tests/test_core.py`): `arm_priors` (the split, equal shrinkage per visitor, empty or zero-weight
  history, no visitors yet, validation); drift favours neither arm with the split prior and does
  with the shared one; `prior_alphas`, `prior_betas` and the history echo; history in the monetary
  projection and the uplift draws; eq. (9.9) equals p̂(1 − p̂)/n with uniform weights and is 0 for a
  certain event; the standard error at the calibration note's worst margin case is above the Kish
  form and matches the spread measured there (0.00135); the standard errors against the spread
  over seeds; `lift_prior=None` is `DEFAULT_LIFT_PRIOR`; the deprecations; the public API and
  schemas.
- **Calibration** (`tests/calibration/test_bayesian_rules.py`, calibration note §10.7): cells of
  the default prior, of history split by visitors on the grid of §5.3, of lift priors and of the
  margin by the standard error; the shared informed prior as reference rows; no expected failure.
- **R oracle** (base R): notebook 18 (33 checks, about 10 s) checks `arm_priors` and the engine's
  `prior_alphas` against the formula and the equal shrinkage, `mc_standard_error` and the engine's
  weights on R's own Beta draws, and the engine's standard error against the spread over 300 R
  seeds (the Kish form falls short of it by more than 15% under the two priors the data
  contradict). Notebook 15 is rebuilt for the default prior, the split history and the shared
  reference (146 checks, about 45 s). Notebook 03 uses the default prior in its references
  (48 checks).

## 8. Sources

- Gronau, Q. F., Raj K. N., A., Wagenmakers, E.-J. (2021). Informed Bayesian inference for the
  A/B test. Journal of Statistical Software (volume and issue to check); arXiv:1905.02068v6.
  Tier 1, read in the arXiv PDF: model §3.1, eq. (1); priors §3.3 (default N(0, 1) on the log odds
  ratio, zero-centred; the dependence between the rates and the reference to Howard 1998). Used
  for the structure of §3.1. FOE's prior is on the log ratio, with Beta arms, and is checked by
  calibration (§5.2).
- Howard, J. V. (1998). The 2 × 2 table: a discussion from a Bayesian viewpoint. Statistical
  Science 13(4), 351–367. Open on the publisher's site, but not read: the page did not serve to
  an automated reader. Cited here only through Gronau et al.; nothing in this note rests on it
  alone.
- Owen, A. B. (2013). Monte Carlo theory, methods and examples, chapter 9 (author's site). Tier 1:
  self-normalised estimate eqs. (9.6)–(9.7), delta-method variance eq. (9.8), its estimate
  eq. (9.9), Kish effective sample size eq. (9.13), and §9.3 on its not depending on f.
- Kerman, J. (2011). Neutral noninformative and informative conjugate beta and gamma prior
  distributions. Electronic Journal of Statistics 5, 1450–1470. Only the candidate prior
  Beta(⅓, ⅓) of §5.1, which is not adopted. Not read beyond the abstract.
- The split prior of §3.2 is FOE's construction. No source states it. It is checked by the
  calibration cells and the R oracle.

## 9. Decisions

1. **Default lift prior N(0, 1) on log(p₁/p₀)** when the caller passes none (§3.1, §5.2). It is
   the only candidate that holds the flat-prior grid, at a power cost confined to small counts
   (§5.4). Alternatives: s = 0.5, which also holds the grid but is more conservative at small
   counts; Jeffreys's Beta(½, ½) on each arm with no lift prior, which fails 10 of 45 cells
   (§5.1); a normal prior on the log odds ratio as in Gronau et al., which leaves the conjugate
   draws.
2. **No opt-out.** `lift_prior=None` means the default; a caller who wants a weaker prior passes
   a wider one. The posterior without a lift prior is the defect this note fixes. Alternative: a
   sentinel that restores it, as a flagged reference route.
3. **Arms keep Beta(1, 1).** With the lift prior, Beta(½, ½) is 0.25 points lower at the worst
   cell (§5.2), not enough to change a default that callers see in `prior_alphas`. Alternative:
   Jeffreys's prior.
4. **History split in proportion to the observed visitors** (§3.2), which keeps the engine
   stateless. Alternatives: the planned allocation, which needs a new input; the history on the
   control only, which after drift pulls the control alone and biases every split against the
   challenger.
5. **History is an argument.** `history=` (conversions, visitors, weight) on
   `run_probability_analysis`, `run_monetary_projection` and `simulate_uplift_distributions`
   builds the split prior on top of the arms' Beta prior. `get_informed_beta_prior` warns that it
   is deprecated; a `beta_prior` given by hand is still shared by the arms, with the known issue
   documented. Alternative: `beta_prior` accepting a history object as well as a `BetaPrior`.
6. **Monte Carlo standard error by Owen's eq. (9.9)** for `prob_beat_control` and
   `prob_being_best` (§3.3, §5.5). Alternative: the Kish margin with a correction factor, which
   no source gives.
7. **New fields `prob_beat_control_mc_se` and `prob_being_best_mc_se`** on `BayesianResult` and
   the monetary rows (additive, so no major version); `mc_margin(se=…)`; the (p, ess) form warns
   that it is deprecated. Alternative: keep `mc_margin(p, ess)` and change what `ess` means, which
   would change a field's meaning without changing its name.
8. **Release:** a `fixed` fragment in the next minor release. Every default Bayesian result
   changes a little, and results with history or a lift prior change more.
