# A lift prior from past experiments (roadmap item C1.16)

Status: **implemented 2026-12-20**; decisions in §10. Settled during implementation:

- **Solver:** the maximum-likelihood weights are found by a log-barrier interior-point method
  (Boyd & Vandenberghe 2004, §10.2 and Algorithm 11.1) instead of EM. R notebook 22 found EM
  stopping up to 0.004 below the maximum log likelihood at K = 100, and certifying the maximum
  took EM up to 200,000 iterations. The barrier method is within 1e-7 of the maximum on 600
  simulated histories of 10–1,000 experiments, in about 10 ms a fit. The estimator is unchanged.
- **Monte Carlo:** the top-up of decision 6 applies to `run_probability_analysis`,
  `run_monetary_projection` and `simulate_uplift_distributions`; a result's `n_samples` is the
  number of draws used, and the settings echo keeps the number requested.
- **Settings:** `LiftPriorSettings` gains optional `scales` and `weights`; for a mixture,
  `mean_log_lift` is 0 and `std_log_lift` is the mixture's standard deviation (a property of
  `MixtureLiftPrior`). No quantiles field.
- **New flag `low_effective_sample_size`** (diagnostic, every lift prior), below a Kish effective
  sample size of 1,000. With a prior fitted on 10 past experiments close to a point mass and an
  effect far outside it, all the engine's draws can lie on one side of 0: a report of 1.0 where
  the posterior under the prior is about 0.6. The flag catches most such cases, not all. At K ≥ 30
  the flagged reports of 0.95 or more were all right.
- **Calibration** runs on the engine, with a closed-form screen choosing which new experiments go
  to the engine (`tests/calibration/_lift_prior_history.py`); gate and reference cells are two
  modules. Per-bin reliability is reference only: §5.3 measured gaps up to 0.10. Engine
  measurements: from K = 30 the share right is 0.928–0.998 in the normal and t worlds (N(0, 0.02)
  at K = 30: 0.928, against 0.950 in the closed-form prototype).

The Bayesian engine's probabilities are calibrated under the prior it uses (C1.7,
[calibrated statements](../design/calibrated-statements.md) §2). When a user's true effects are
much smaller than that prior allows, they are not. At true lifts of about ±2% and 5,000 visitors
an arm, the C1.7 reliability world found that reports of 95% or more are right in 66% of
experiments under the default prior N(0, 1) on the log lift. The narrow prior N(0, 0.1) helped
little, because the real spread of effects is a property of the user's experiments, not of the
method.

This note estimates that spread from the user's past experiments and offers it as the lift
prior. The default does not change: without past experiments the engine keeps N(0, 1) (C1.15).

## 1. Model

Past experiment i (i = 1, …, K) compared a challenger with a control on the same metric. Its
observed log lift and standard error are

    yᵢ = log(x₁ᵢ/n₁ᵢ) − log(x₀ᵢ/n₀ᵢ),   sᵢ² = 1/x₁ᵢ − 1/n₁ᵢ + 1/x₀ᵢ − 1/n₀ᵢ,

the delta-method variance of a log ratio of two rates. The model is the two-stage model of
empirical Bayes:

    yᵢ | θᵢ ~ N(θᵢ, sᵢ²),   θᵢ ~ g, independently,

with θᵢ the experiment's true log lift and g the distribution of true lifts across the user's
experiments. Stephens (2017, eq. (2.4)) and Azevedo et al. (2019, eq. (10)) use this model, and
so do Goldberg and Johndrow (2017, eq. (9)). The sᵢ are treated as known.

The engine's lift prior is a density on t = log(p₁/p₀) for each challenger. Its weights are
∏ g(tᵢ) over the draws (the C1.15 note, §1.1). An estimate ĝ of g is therefore a lift prior, and
any density can serve, not only a normal one.

Two assumptions carry the method, and the data cannot check either:

- **The new experiment is like the past ones.** Its true lift is another draw from g: same metric,
  same kind of change, same population. Past experiments on another metric or another product
  describe another g.
- **The past experiments are all the experiments, not a selection.** If only the shipped or the
  significant ones are passed, the ŷᵢ are selected for being large, and ĝ is too wide.

## 2. What is known about g

Three sources fit g to real A/B tests. All three find it centred near zero with tails much
heavier than a normal's:

- Azevedo et al. (2019, §4.4–4.5, Table 2): 1,450 Bing experiments (Table 1), g a Student t
  fitted by maximum likelihood (eq. (9)–(11)). For their main metric the tail coefficient is
  ν = 1.31 (standard error 0.149); ν = 3 and ν = 2 are both rejected (p < 0.001). Their companion
  overview (Azevedo, Deng, Montiel Olea and Weyl 2019, Figure 1) draws the posterior mean under
  this prior: small observed effects are shrunk hard, outliers hardly at all, and a normal prior
  fitted to the same data gets both wrong.
- Goldberg and Johndrow (2017, §3): eBay's experiments in 2016, g a Student t fitted by MCMC
  with a half-Cauchy prior on the scale, ν = 2.31. They note that "some regularization in our
  setting is wise" when ν is estimated.
- Deng (2015), as described by Azevedo et al. (2019, overview §II.A): g a point mass at zero plus
  a normal, fitted by EM.

So the shape matters, and the number of past experiments a user has (tens, not thousands) limits
how much shape can be estimated.

## 3. Candidate estimators

All of them maximise, or average over, the marginal likelihood

    L(g) = ∏ᵢ ∫ φ(yᵢ; θ, sᵢ²) g(θ) dθ.

1. **Normal, centred at 0, τ by maximum likelihood:** g = N(0, τ²). It fits the engine's
   `LiftPrior` as it is. τ̂ can be 0, and the prior is then a point mass. Veroniki et al. (2016,
   §3.1) note that between-study variance estimates are "particularly inaccurate when the number
   of studies … is small", and that truncation at zero is common there.
2. **Normal, centred at 0, τ averaged over its posterior:** a uniform prior on τ (Gelman 2006,
   §3.2 and §5.1: uniform on the standard deviation, "unless the number of groups J is low (below
   5, say)"). The lift prior is then ∫ N(0, τ²) p(τ | y) dτ, a scale mixture of normals that
   keeps mass on larger τ when the data cannot rule them out.
3. **Normal with an estimated centre, by restricted maximum likelihood (REML):** g = N(μ, τ²).
   This is the meta-analysis model (Veroniki et al. 2016, Table 2).
4. **Student t by maximum likelihood:** g = μ + s·t_ν, as Azevedo et al. (2019, eq. (9)) fit it.
5. **Zero-centred scale mixture of normals:** g = Σₖ πₖ N(0, σₖ²) on a fixed grid of σₖ, with
   the weights πₖ by maximum likelihood. This is Stephens's unimodal construction (2017,
   eq. (2.3) and (2.5)), which approximates any distribution that is unimodal and symmetric about
   0, fat tails included. The fit is convex in π (Stephens, §2.2: interior point, or "a simple EM
   algorithm can also work well"). The draft uses EM, the grid σₖ = 0.001·√2ᵏ for k = 0, …, 21
   (0.001 to 1.45 on the log-lift scale), without Stephens's point mass and penalty (§5.2).
6. **The same mixture around an estimated centre μ,** with μ and π by maximum likelihood, and
   the same behind a likelihood-ratio gate that keeps the centre at 0 unless the data reject it
   (§5.5).

A nonparametric maximum-likelihood g (Kiefer–Wolfowitz) is not a candidate. Its estimate is
discrete with at most K atoms, so its tails "are never fat" (Azevedo et al. 2019, footnote 27),
and a discrete prior would make the engine's weights zero between atoms.

## 4. Edge cases

- **An arm with no conversions** in a past experiment: yᵢ and sᵢ are undefined (decision 3).
- **Few past experiments:** with K = 10 every estimator's g is noisy, and estimators 1, 3, 4 and 6
  can collapse to a point mass (§5.1). There is a floor on K (decision 4).
- **A past experiment with several challengers** gives one comparison per challenger. The
  comparisons share their control, so they are not independent. Counting them as independent
  overweights that experiment slightly (decision 3).
- **A ĝ narrow next to the new experiment's posterior:** the engine's importance weights then
  vary a lot, and its effective sample size falls (§5.4, decision 6).
- **The current experiment among the past ones:** its own data would enter twice. The caller
  must leave it out; the engine cannot tell.

## 5. Evidence

Prototype (normal approximation on the log lift, base rate 3%):

- **Past experiments:** K = 10, 30, 100, 300, each with visitors drawn log-uniformly from 5,000
  to 100,000 an arm, so sᵢ is 0.025 to 0.11.
- **New experiments:** 5,000 or 50,000 visitors an arm; 20,000 of them for each of 20 histories,
  so 400,000 a cell.
- **The posterior** P(θ > 0 | y) under each fitted prior, in closed form for normal mixtures.

On 300 experiments with K = 100 past ones, the closed form agrees with the engine's own
construction to within 0.018 (mean 0.0035), and the same experiments are reported at 0.95 or
above. The engine's construction here is Beta(1 + x, 1 + n − x) draws per arm, weighted by ĝ on
the log lift.

The worlds are C1.7's three normal ones plus four that C1.7 did not have:

| World | True log lifts | Why |
|---|---|---|
| N(0, 0.02), N(0, 0.05), N(0, 0.15) | normal, sd about ±2%, ±5%, ±15% | C1.7 §3.2 |
| shifted | N(−0.01, 0.02): most changes slightly hurt | a centre away from 0 |
| t₁.₃ | 0.005 · t with 1.3 degrees of freedom | Bing's tail coefficient (§2) |
| t₂.₃ | 0.02 · t with 2.3 degrees of freedom | eBay's (§2) |
| spike | 70% exactly 0, 30% N(0, 0.05) | many changes do nothing (Deng's model) |

The default prior's rates reproduce C1.7's engine measurements. At 5,000 visitors its reports of
0.95 or more are right in 0.64 (C1.7: 0.655) at sd 0.02, 0.80 (0.791) at 0.05 and 0.963 (0.962)
at 0.15; at 50,000 visitors, in 0.85 (0.874), 0.965 (0.978) and 0.994 (0.996).

### 5.1 Reports of 0.95 or more: the share that is right

50,000 visitors an arm. Each cell gives the share of reports with P ≥ 0.95 whose effect is truly
positive, and in parentheses how many experiments in 1,000 get such a report. "Oracle" is the
true g, calibrated by construction (C1.7 §2).

K = 30 past experiments:

| World | Default N(0, 1) | Normal, τ posterior (2) | Student t (4) | Mixture (5) | Mixture, centred (6) | Oracle |
|---|---|---|---|---|---|---|
| N(0, 0.02) | 0.850 (75) | 0.930 (3.8) | 0.510 (103) | **0.950** (1.8) | 0.546 (55) | 0.963 (1.6) |
| N(0, 0.05) | 0.965 (168) | 0.982 (106) | 0.979 (113) | **0.983** (96) | 0.971 (124) | 0.981 (118) |
| N(0, 0.15) | 0.994 (351) | 0.995 (347) | 0.995 (346) | **0.995** (341) | 0.995 (343) | 0.995 (347) |
| shifted | 0.719 (46) | 0.810 (4.4) | 0.870 (1.0) | **0.810** (3.8) | 0.838 (1.6) | 1.000 (0.0) |
| t₁.₃ | 0.749 (69) | 0.862 (15) | 0.514 (283) | **0.944** (6.4) | 0.556 (159) | 0.993 (6.1) |
| t₂.₃ | 0.905 (107) | 0.951 (44) | 0.663 (77) | **0.974** (23) | 0.839 (64) | 0.983 (29) |
| spike | 0.565 (85) | 0.784 (26) | 0.255 (120) | **0.823** (18) | 0.704 (28) | 0.983 (4.9) |

K = 100:

| World | Default | Normal, τ posterior | Student t | Mixture | Mixture, centred | Oracle |
|---|---|---|---|---|---|---|
| N(0, 0.02) | 0.844 (75) | 0.935 (3.2) | 0.528 (54) | **0.940** (2.0) | 0.862 (9.5) | 0.960 (1.6) |
| N(0, 0.05) | 0.966 (168) | 0.982 (113) | 0.981 (115) | **0.985** (100) | 0.981 (112) | 0.981 (118) |
| N(0, 0.15) | 0.994 (350) | 0.995 (346) | 0.995 (347) | **0.995** (340) | 0.995 (344) | 0.995 (346) |
| shifted | 0.720 (47) | 0.829 (2.7) | 0.832 (0.4) | **0.831** (1.9) | 0.843 (0.5) | — (0.0) |
| t₁.₃ | 0.750 (68) | 0.812 (23) | 0.541 (137) | **0.972** (5.9) | 0.578 (98) | 0.989 (6.0) |
| t₂.₃ | 0.905 (106) | 0.947 (48) | 0.977 (27) | **0.982** (23) | 0.970 (31) | 0.980 (28) |
| spike | 0.572 (85) | 0.828 (19) | 0.878 (15) | **0.897** (12) | 0.776 (22) | 0.982 (5.2) |

The mixture at the other history sizes:

- **K = 10:** 0.930, 0.983, 0.996, 0.806, 0.911, 0.961, 0.741 in the order of the table. The
  normal with the τ posterior is within 0.02 of these; its failure on fat tails shows from K = 30.
- **K = 300:** 0.945, 0.984, 0.996, 0.875, 0.991, 0.988, 0.936.

What the tables show:

- **The fitted priors repair the normal and fat-tailed worlds; the default does not.** The default
  is right in 0.75–0.91 of its reports at sd 0.02, t₁.₃ and t₂.₃. The mixture is right in
  0.94–0.98 from 30 past experiments.
- **Normal priors fail on fat tails.** At t₁.₃ the normal fits are right in 0.81–0.86, and no
  better at K = 300 (0.82). A few large effects inflate τ̂, so the many small ones are shrunk too
  little. This is the effect Azevedo et al. describe (§2).
- **Point estimates with a free centre collapse at small K.** The Student t (4) and the centred
  mixture (6) put τ̂ or the scale near 0 at a μ̂ ≠ 0, and every experiment on that side gets a
  report: 0.51 right at N(0, 0.02) with K = 30. REML (3) does the same: at K = 10 it reports 0.20–0.35 of all
  experiments in four of the worlds. The maximum-likelihood normal (1) collapses to τ̂ = 0 instead, a point
  mass at 0 under which no lift is positive. The zero-centred mixture and the τ posterior do
  not collapse.
- **Two worlds stay below 0.95 for every method that does not know g.** In the shifted world the
  zero-centred priors are right in 0.81–0.88: a prior centred at 0 credits "better" more than a
  world of mostly harmful changes supports. Estimating the centre helps only from about 300 past
  experiments (0.94 against 0.88) and collapses below. In the spike world no continuous g can
  say that 70% of effects are exactly 0 (Stephens 2017, §3.1.3: the share of nulls "is not
  identifiable"), and the mixture is right in 0.74 at K = 10 to 0.94 at K = 300. Both are still
  well above the default (0.72, 0.57).
- **At 5,000 visitors the fitted priors make almost no such reports in the small-effect worlds**
  (under 1 in 1,000 at sd 0.02 and t₁.₃, against 51–54 for the default). That is the right
  answer: with effects of ±2% and 5,000 visitors the data cannot show a winner, and the oracle
  makes none either. Where reports are made, the mixture's are right in 0.94–0.99 (K = 30: 0.939
  at sd 0.05, 0.985 at 0.15, 0.991 at t₁.₃, 0.940 at t₂.₃).

### 5.2 Variants of the mixture

At K = 10, 30, 100, in five of the worlds:

- **A Dirichlet penalty on π** (a pseudo-count of 0.5 or 2 per component, a stand-in for
  Stephens's penalty) spreads weight onto the wide components and halves the reports at
  N(0, 0.05) (45 against 95 in 1,000 at K = 30) with no gain in the share right.
- **A coarser grid** (factor 2) changes the shares at 50,000 visitors by at most 0.02.
- **A point mass at 0 added to the grid** changes them by at most 0.01. With sᵢ ≥ 0.025, the data
  cannot tell 0 from 0.001.

Stephens's penalty is meant to keep the share of nulls from being underestimated in
false-discovery-rate work (§2.2). Here it costs power, and the decision rule is about the sign,
which Stephens finds more robust than the null share (§3.1.3).

### 5.3 What the prior costs

At 50,000 visitors and K = 100, the table below gives the share of truly positive effects that
get a report of 0.95 or more:

| World | Default | Normal, τ posterior | Mixture | Oracle |
|---|---|---|---|---|
| N(0, 0.05) | 0.325 | 0.223 | 0.197 | 0.233 |
| N(0, 0.15) | 0.697 | 0.690 | 0.678 | 0.690 |
| t₂.₃ | 0.192 | 0.090 | 0.045 | 0.055 |

- **The default's extra reports are mostly the wrong ones.** At N(0, 0.05) it reports 168 in
  1,000, against the oracle's 118, and 3.4% of the default's reports are wrong. Against the oracle,
  the mixture gives up 15% of the right reports at sd 0.05 and 2% at 0.15.
- **Calibration over all probabilities**, not only above 0.95: the largest gap between the mean
  reported and the true share over ten bins of P (bins with at least 200 reports) at K = 100 and
  50,000 visitors:
    - mixture 0.015–0.10 in the normal and t worlds;
    - normal with the τ posterior 0.008–0.20 (0.20 at t₁.₃);
    - default 0.013–0.25;
    - oracle at most 0.007.

### 5.4 The engine's Monte Carlo error under a fitted prior

The engine reweights 100,000 posterior draws by the prior (C1.15 note, §3.3). A narrow ĝ next to
a wide posterior leaves few draws with weight. With the mixture fitted on K = 100, over 40 new
experiments a cell:

| World | Visitors | Effective sample size, median (minimum) | Largest `prob_beat_control_mc_se` |
|---|---|---|---|
| N(0, 0.02) | 5,000 | 8,700 (555) | 0.021 |
| N(0, 0.02) | 50,000 | 19,300 (4,700) | 0.008 |
| t₁.₃ | 5,000 | 6,500 (690) | 0.019 |
| t₁.₃ | 50,000 | 18,000 (6,100) | 0.007 |
| N(0, 0.15) | 5,000 | 73,600 (16,300) | 0.002 |

A standard error of 0.02 can move a probability across 0.95. The engine reports it (C1.15),
but a decision at the threshold needs it smaller (decision 6).

### 5.5 A gate for the centre

An estimated centre would help in a world of mostly harmful changes, if it were used only where
the data support it. The gate tested: fit both the zero-centred mixture (5) and the centred one
(6). Use the centred one only when twice the gain in log-likelihood exceeds a χ²₁ critical
value: 3.84, 6.63 or 10.83 (5%, 1%, 0.1%), or 3.84 from 100 past experiments only. The share
right among reports of 0.95 or more is at 50,000 visitors, 20 histories a cell:

| World | K | Zero-centred | Centred, always | Gate 3.84 | Gate 6.63 | Gate 10.83 | Gate 3.84, K ≥ 100 |
|---|---|---|---|---|---|---|---|
| shifted | 100 | 0.831 | 0.843 | 0.783 | 0.788 | 0.807 | 0.783 |
| shifted | 300 | 0.875 | 0.944 | 0.944 | 0.921 | 0.896 | 0.944 |
| t₁.₃ | 100 | 0.972 | 0.578 | 0.565 | 0.972 | 0.972 | 0.565 |
| t₁.₃ | 300 | 0.991 | 0.770 | 0.766 | 0.763 | 0.991 | 0.766 |

In the other five worlds the gated shares match the zero-centred mixture's within 0.02 at
50,000 visitors.

- **The gate fires in a world whose centre is 0.** Under Bing-like fat tails (t₁.₃) the few large
  effects pull the centred fit off zero, and its gain in likelihood passes even the 1% test
  (0.763 right at K = 300).
- **A gate strict enough to avoid that** (10.83) no longer helps the world it is for: 0.896
  against 0.875 at K = 300, and worse at K = 100 (0.807 against 0.831).

No gate on this grid helps the shifted world without harming a zero-centred one. What is
plausible cannot be told apart from what fat tails produce, so the centre stays 0 (decision 2).

### 5.6 Runtime

Fitting the mixture by EM takes milliseconds for K up to 300. The prototype grid (7 worlds,
4 history sizes, 7 estimators, 20 histories, 400,000 new experiments a cell) ran in about 3½
minutes on 8 processes, mostly in the Student t fits.

## 6. What no estimator fixes

- **A world unlike its history.** If the new experiment's change is of another kind than the past
  ones (a pricing change after years of layout tests), its true lift is not a draw from ĝ, and the
  probabilities are calibrated to the wrong world. The docs say so; no check is possible.
- **Selected histories.** Passing only shipped or significant experiments widens ĝ. The
  probabilities then lean towards the default's overconfidence, not past it.
- **Mostly harmful or mostly null changes**, with tens of past experiments (§5.1). The zero-centred
  prior still overstates "better" there, at 0.81–0.94 right instead of 0.95.

## 7. Output

As decided in §10.

- **`foe.bayesian.estimate_lift_prior(...)`.** It takes past experiments as counts, one row per
  challenger-control comparison: control conversions and visitors, challenger conversions and
  visitors. It refuses fewer than 10 rows and a row with no conversions in an arm. It returns a new `MixtureLiftPrior`: `scales`, `weights`, `n_experiments`, and
  the fit's log-likelihood and spread (the quantiles of ĝ). It is a plain dataclass with a JSON
  schema, as `LiftPrior` is, so a caller can store it and pass it again: the engine stays
  stateless.
- **`lift_prior=`** on `run_probability_analysis`, `run_monetary_projection` and
  `simulate_uplift_distributions` accepts a `MixtureLiftPrior`. The weights are its density on
  each challenger's log lift. The settings echo records the prior.
- **`prior_prob_positive_lift`** of a zero-centred mixture is 0.5.
- **Docs:** the C1.7 reliability section of `risk-flags.md` and the Bayesian docs gain the tables
  of §5.1 and the limits of §6.
- **Fragment** `lift-prior-history.added.md`, in the minor release after stage 3.

## 8. Validation

- **Unit tests:**
    - the EM fit against a direct maximisation of L(π) (softmax weights, a general optimiser) on
      fixed data;
    - the marginal likelihood never decreasing over EM iterations;
    - a mixture with one scale equalling `LiftPrior` with that scale in the engine;
    - input validation, the JSON round trip and the public API.
- **Calibration slice** `tests/calibration/test_lift_prior_history.py`. The engine itself runs on
  new experiments under a prior fitted on K past experiments drawn from the same world, in the
  C1.7 reliability style:
    - **gate cells:** the share right among reports of 0.95 or more, and the per-bin reliability,
      in the normal worlds and the two t worlds from K = 30;
    - **reference rows:** K = 10, the shifted world and the spike world.
  It is timed on one cell before the full run, with a target of a few minutes.
- **R oracle**, notebook 22 (base R):
    - the EM weights' log-likelihood against `optim` on the same likelihood;
    - the engine's probability under a mixture prior against a grid integration over the two
      Beta posteriors with the mixture as a weight, as notebook 19 does for the normal prior;
    - the one-scale mixture against the normal-prior result.
- **Worked case:** none published for this construction. The Bing and eBay fits (§2) report
  Student t parameters, not a mixture, and their data are not public.

## 9. Sources

- **Stephens (2017)**, *False discovery rates: a new deal*, Biostatistics 18(2), 275–294. Tier 1,
  open on PubMed Central (PMC5379932), read in part (§1–§3.2 in full; §4 and the Supplementary
  Information not read). Used:
    - the model, eq. (2.1)–(2.5), with the unimodal assumption of §2.1;
    - fitting π by maximum likelihood (§2.2: convex; interior point or EM);
    - the local false sign rate, eq. (2.7);
    - the non-identifiability of the null share and the robustness of the sign (§3.1.3);
    - the slight anti-conservatism under a bimodal g (§3.1.2).
  The grid and the penalty of the Supplementary Information are not used; the grid of §3 is FOE's.
- **Azevedo, Deng, Montiel Olea, Rao and Weyl**, *A/B testing with fat tails*. Tier 1: working
  version of 9 August 2019 on the first author's site; the published version (Journal of
  Political Economy 128(12), 2020) was not compared with it. Used: §4.2 (data, 1,450
  experiments, Table 1), §4.4 eq. (9)–(11) (Student t g by maximum likelihood), Table 2 (ν =
  1.31), footnote 27 (a nonparametric maximum-likelihood g has no fat tails).
- **Azevedo, Deng, Montiel Olea and Weyl (2019)**, *Empirical Bayes estimation of treatment
  effects with many A/B tests: an overview*, AEA Papers and Proceedings 109, 43–47. Tier 1, on
  the first author's site. Used: Figure 1 and its notes (the fitted t prior, ν = 1.309; the
  posterior mean under fat-tailed and normal priors), §II (estimation approaches, and the
  description of Deng 2015).
- **Goldberg and Johndrow (2017)**, *A decision theoretic approach to A/B testing*,
  arXiv:1710.03410v1. Tier 1. Used: eq. (9) (normal observations, Student t true lifts), §3
  (eBay 2016, MCMC fit, half-Cauchy prior on the scale following Gelman, ν = 2.31, "some
  regularization … is wise").
- **Gelman (2006)**, *Prior distributions for variance parameters in hierarchical models*,
  Bayesian Analysis 1(3), 515–534. Read in the preprint of 5 February 2004 (EconWPA); the
  published version did not serve to an automated reader. Used: §3.2 (uniform prior on the
  standard deviation, improper posterior with J ≤ 2), §4.2 (three groups: heavy right tail of
  τ's posterior), §5.1 ("unless the number of groups J is low (below 5, say)").
- **Veroniki et al. (2016)**, *Methods to estimate the between-study variance and its
  uncertainty in meta-analysis*, Research Synthesis Methods 7(1), 55–79. Tier 1, open on PubMed
  Central (PMC4950030), read in part (§1–§3.2). Used: the random-effects model (Table 2), the
  DerSimonian–Laird estimator and its truncation at zero (§3.1), inaccuracy with few studies
  (§1), the abstract's preference for Paule–Mandel and REML. The Paule–Mandel and REML equations
  (§3.3 onwards) were not read; estimator 3's REML is the standard restricted likelihood, checked
  only by the prototype.
- **Deng (2015)**, *Objective Bayesian two sample hypothesis testing for online controlled
  experiments*, WWW '15 Companion. Open on the conference archive, but the server dropped the
  connection twice. Tier 2, cited only as described by Azevedo et al. (2019, overview §II.A).
- The C1.7 note (§3.2) for the reliability worlds, and the C1.15 note (§1.1, §3.3) for the
  engine's weights and Monte Carlo standard error.

## 10. Decisions

Each decision states what was chosen and why; the alternative follows.

1. **Estimator: the zero-centred scale mixture of normals on a fixed grid, weights by maximum
   likelihood (EM)** (§3, estimator 5). It is the only candidate right in at least 0.94 of its
   reports in the normal and fat-tailed worlds from K = 30, and it does not collapse at K = 10
   (§5.1). Alternatives:
    - the normal with τ averaged over its posterior (2): as good on normal worlds and a little
      better calibrated in the middle bins, but right in only 0.81–0.86 at t₁.₃, where real A/B
      effects appear to be (§2);
    - the Student t by maximum likelihood (4), as Azevedo et al.: good from K = 100, but it
      collapses at K ≤ 30;
    - a normal `LiftPrior` (1), which needs no engine change: it collapses to a point mass at
      small K and fails on fat tails.
2. **Centre: 0.** An estimated centre was wanted where the data make it plausible, with a gate to
   decide that. No likelihood-ratio gate tested holds: the gates that help the world of mostly
   harmful changes also fire under fat tails with a true centre of 0, and lose up to 0.41 of the
   share right there (§5.5). The zero-centred prior favours neither direction, as the C1.15
   default does, and does not collapse. Alternatives:
    - an estimated centre, always (6): it collapses below about 100 past experiments (0.55 right
      at K = 30 in the N(0, 0.02) world);
    - an estimated centre behind a gate, if a gate is found that tells a shifted world from fat
      tails.
3. **Inputs: past experiments as counts, one row per challenger-control comparison; a row with
   no conversions in an arm is refused.** Counts give each experiment's log lift and standard
   error exactly as the engine computes them, and no caller has to compute a standard error.
   Rows of a several-challenger experiment are taken as independent, which the docs state.
   Alternatives:
    - log lifts with standard errors as a second input form;
    - add ½ to every count of a row with a zero cell;
    - take only the first challenger of a multi-challenger experiment.
4. **At least 10 past experiments, refused below.** The docs give the tables for 10, 30 and 100.
   From 30 the share right is at least 0.94 in the normal and t worlds. Alternatives:
    - at least 30;
    - a new risk flag below 30 (a new code, allowed in a minor version).
5. **API: `estimate_lift_prior` returns a `MixtureLiftPrior`, which `lift_prior=` accepts** (§7).
   The prior is visible, can be stored and passed again, and the engine stays stateless.
   Alternatives:
    - a `past_experiments=` argument on each engine method, fitting inside every call;
    - returning the closest normal `LiftPrior`, which needs no engine change but loses the fat
      tails that make the estimator work.
6. **Monte Carlo error: under a `MixtureLiftPrior` the engine adds batches of draws until
   `prob_beat_control_mc_se` is at most 0.005, up to 10 times `n_samples`** (§5.4). At the worst
   measured cell that brings 0.021 to about 0.007, and it costs nothing when the prior is wide.
   The draws stay seeded. Alternatives:
    - keep the fixed draws and the reported standard error, with the docs telling the caller to
      raise `n_samples`;
    - draw from the prior's mixture components times the normal approximation to the
      likelihood, and reweight by the exact Beta likelihood, which keeps the effective sample
      size high but replaces the C1.15 construction.
7. **Calibration and oracle as in §8**: gate cells in the normal and t worlds from K = 30;
   reference rows for K = 10, the shifted world and the spike world; R notebook 22. Alternative:
   gate only K = 100.
8. **Release: an `added` fragment, in the minor release after stage 3.** Nothing changes for a
   caller who does not pass a `MixtureLiftPrior`. Alternative: none.
