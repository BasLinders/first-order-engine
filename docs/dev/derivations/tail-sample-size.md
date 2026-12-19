# Sample size from the tail of historical data (roadmap item C1.12)

Status: **implemented 2026-12-19**; decisions in §10. Settled during implementation:

- **Accuracy at ε = 0.01.** §5.2 measured only the 1:4 split. The calibration slice adds 1:9, and
  there the planned size does not hold 0.01: the right tail reached +0.0127 (Gamma 0.25),
  +0.0119 (lognormal 1) and +0.0115 (lognormal 0.5), Monte Carlo SE 0.0011. Over all 16 cells the
  worst is 1.27·ε at ε = 0.01 and 1.32·ε at ε = 0.005, within the gate of 1.4·ε. The docs say
  "up to 1.3 times the tolerance". At a quarter of the planned size the error is about twice the
  tolerance (up to +0.0256 at ε = 0.01), as the first-order term predicts.
- **Rounding.** The control size is rounded up, so §3.3's example has 1,232 in the control, not
  1,231. Each challenger gets ⌈k·n_x⌉, rounded at 10⁻⁹ first so that floating-point noise
  (0.3·10 in float64) adds no unit.
- **Invalid inputs.** `calculate_tail_sample_size` returns `None` sizes and a conclusion that
  starts "Invalid inputs", because 0 is a valid answer (equal arms). The continuous planner keeps
  its 0 for invalid input, which now includes an invalid `allocation`.
- **Combined size.** `power_plan=` takes a result of `calculate_fixed_sample_size_continuous`
  with the same allocation. It adds `binding` ("tail" or "power"), `n_control_planned`,
  `n_per_challenger_planned` and `total_n_planned`, and the conclusion names the binding one.
- **Other inputs and outputs.** `unit` only sets the wording, as in the other continuous planners.
  `sample_skewness` and `skewness_growth_ratio` are public on `PretestEngine`. The growth ratio is
  `None` when the first tenth has fewer than three distinct values or a skewness of 0. With an
  unequal split, the continuous planner's `n_per_variant` is the control's size.
- **Validation.** Unit tests in `tests/test_pretest_tail.py`. The calibration module
  `tests/calibration/test_tail_sample_size.py` has 16 cells plus a check of its Welch statistic
  against `welch_from_summaries`, about 2 minutes. It draws only the nonzero values of the
  zero-inflated cells. R notebook 20 has 134 checks and takes about 30 s.

The C1.11 note (§3.3) showed that no test of a mean can hold its level over every heavy-tailed
distribution: a sample that has not drawn the tail cannot reveal it (Bahadur and Savage 1956). On
data that are not lognormal, Welch's test keeps its heavy-tail cells as strict expected failures
(`HEAVY_TAILS`). What stays possible happens before the experiment: the size at which the normal
approximation of the test statistic is close enough can be planned from the metric's history.

This note derives that size from the first-order Edgeworth term of the two-sample Welch statistic
(Gong et al. 2025, Theorems 1–3). It measures how accurate the size is and how well historical data
estimate it, and adds a planner option. The main finding fixes the scope: under the null both
arms have the history's distribution, so the first-order term is proportional to the difference in
arm sizes and vanishes for equal arms. The requirement binds only when traffic is split unevenly.

## 1. Audit

### 1.1 What the planner computes

`calculate_fixed_sample_size_continuous` (`foe/pretest/sample_size.py`) returns `n_per_variant`
for an unpooled z-test of means with equal arms: `num_variants` arms of the same size, the control
variance from the caller, and the challenger variance equal to it or scaled with the lift
(`variance_scaling`). The critical value comes from `get_z_alpha` (`foe/pretest/core.py`):
z_{1−α/2} two-sided, z_{1−α} one-sided, and Holm–Bonferroni's first step with more than one
challenger. `calculate_fixed_sample_size_rpv` passes per-visitor moments to it. No planner takes an
allocation ratio, and none uses any moment beyond the variance.

### 1.2 Which tests the size is for

FOE compares raw means with a studentized statistic on these routes: Welch's ANOVA and Games–Howell
on the heuristic route when the data fail both the normality check and the lognormality check
(C1.11, decision 5), the behavioral Welch test, and the monetary z-interval. The Gamma route tests
log means, and the lognormal route uses Krishnamoorthy and Mathew's generalized variable. Neither
is a Welch statistic on the raw values, so this note does not size them.

## 2. Criterion

Two arms: control X with n_x units, challenger Y with n_y = k·n_x units, total N = n_x + n_y. Let T
be Welch's statistic (X̄ − Ȳ)/√(s_x²/n_x + s_y²/n_y), and let α_L and α_R be the probabilities that a
two-sided test at level α rejects with T < 0 and with T > 0 when the means are equal. The
criterion, from Gong et al., is

  max(|α_L − α/2|, |α_R − α/2|) ≤ ε,

so each tail misses its nominal level by at most ε. A one-sided test uses the single tail it
tests, at level α (§3.5).

ε is the user's tolerance for the error of the normal approximation, a level like α. It is not a
bound on the data, so FOE does not need to set a tail bound in advance (C1.11 §3.3, §8).

## 3. Method

### 3.1 Edgeworth expansion of Welch's statistic

Gong et al. (2025), eq. (1) and Theorem 1, write moments per arm: means μ, standard deviations σ,
skewness γ = E(X − μ)³/σ³ and kurtosis τ = E(X − μ)⁴/σ⁴. The skewness of the difference is

  γ_D = √(1 + k) · (γ_y σ_y³ − k² γ_x σ_x³) / (√(N k) · (k σ_x² + σ_y²)^{3/2}),

which agrees with the C1.11 note's derivation. The distribution function of T is

  G(x) = Φ(x) + φ(x)·{q₁(x) + q₂(x)} + O(N^{−3/2}),  q₁(x) = (γ_D/6)(2x² + 1),

with q₂ of order 1/N (their eq. (6); it uses the kurtosis). In the left tail at x = −z, the
deviation of the rejection rate is φ(z)·q₁(z). In the right tail it is −φ(z)·q₁(z) plus the same
q₂ term. To first order the two tails move by equal amounts in opposite directions, which is why
the two-sided rate hides the error and the per-tail criterion of §2 does not.

### 3.2 Minimum size (Theorem 3)

With z = z_{1−α/2},

  a₁ = (1/6)(2z² + 1) φ(z) · √((1 + k)/k) · (γ_y σ_y³ − k² γ_x σ_x³) / (k σ_x² + σ_y²)^{3/2},

so that φ(z)q₁(z) = a₁/√N, and

  N_min⁽¹⁾ = (a₁/ε)²  (a₁ ≠ 0).

Theorem 3 also gives a second-order size N_min⁽²⁾ from a₁ and a coefficient a₂ of the q₂ terms,
which needs finite sixth moments. Two misprints in the paper's text are noted here and do not
affect a₁: in the definitions after eq. (1) the kurtosis τ_x is divided by σ_y⁴ instead of σ_x⁴,
and the second maximum in the theorem repeats α_L where α_R is meant.

### 3.3 Same distribution in both arms

The planner works under the null, so both arms have the history's distribution: γ_x = γ_y = γ and
σ_x = σ_y. Then σ cancels, and with c(z) = (2z² + 1) φ(z)/6:

  a₁ = c(z) · γ · (1 − k)/√k,  N_min⁽¹⁾ = (c(z) γ / ε)² · (k − 1)²/k.

- **Equal arms (k = 1):** a₁ = 0, so there is no first-order requirement. What is left is of order
  1/N, and in the simulations of §5.2 equal arms do not bind.
- **Symmetric in k and 1/k:** a 1:4 split needs the same total as 4:1.
- **Per arm:** n_x = N/(1 + k). As k grows, n_x tends to (c(z) γ/ε)². That is the one-sample
  size, because the smaller arm alone then sets the skewness.
- **Only γ is needed.** Kurtosis enters only through N_min⁽²⁾.

At α = 0.05 two-sided, c(z) = 0.08459. For ε = 0.01, a 1:4 split and γ = 6.18 (lognormal with log
standard deviation 1), N_min⁽¹⁾ = 6,157 in total, 1,231.4 in the control (1,232 rounded up).

### 3.4 Cross-check with the one-sample rule

Kohavi et al. (2014, rule 7) need 355·γ² observations per variant before the mean of a skewed
metric is close to normal. Their bound keeps both tails of a 95% interval between 0.02 and 0.03.
They derived it from Boos and Hughes-Oliver (2000), which is paywalled and not used here. For one
studentized mean, the first-order term of §3.1 gives n = (c(z) γ/ε)². At ε = 0.005 (their band)
that is 286·γ², and 355·γ² is the same formula at ε = 0.0045. Kohavi et al. also note that with
equal arms and the same distribution in both arms the difference is symmetric under the null, so
the rule then gives no useful bound. That is §3.3's k = 1, reached by a separate argument.

### 3.5 One-sided tests and several challengers

- **One-sided:** z = z_{1−α}. The first-order deviation in the tested tail is +a₁/√N or −a₁/√N,
  depending on the direction tested. A negative deviation makes the test conservative and costs
  power. FOE uses |a₁| either way (decision 5).
- **Several challengers:** each challenger j is compared with the control and has its own
  k_j = n_{y,j}/n_x. The critical value is `get_z_alpha`'s per-comparison z, and ε applies to that
  comparison's nominal tail. The control size is the largest n_x over the comparisons.

### 3.6 Skewness from the history

The planner needs γ of the metric in the unit the test uses: per visitor including the zeros, or
per transaction. The sources are:

- **Plug-in:** the sample skewness of the history, m₃/m₂^{3/2}. Gong et al. (§4.2) propose it, or
  priors built from past experiments.
- **User-supplied:** γ computed elsewhere, for example by SQL over a larger history (two passes,
  or the raw power sums). The planner then never sees the rows.
- **Parametric fit:** for example a lognormal fit, γ = (w + 2)√(w − 1) with w = exp(s²).

The plug-in has the problem C1.11 found in the test itself. For heavy tails the sample skewness is
biased low, by a lot, until the history has drawn the tail (§5.4). Bahadur and Savage apply to the
history as much as to the experiment: no finite history guarantees an estimate of γ. The planner
can report the estimate and say that it is a lower bound when the tail is heavy. It cannot correct
it without a tail model.

## 4. Edge cases

- **γ = 0 or k = 1:** no first-order requirement. The planner reports a tail size of zero, and the
  power size governs.
- **History with fewer than 3 distinct values, or zero variance:** skewness is undefined. Invalid
  input, as the planners already treat zero variance.
- **Non-finite values in the history:** rejected, as in the other entry points.
- **Very large γ:** the size grows as γ². Gong et al. report hundreds of millions for some online
  metrics. The planner returns the number. It does not cap it.
- **ε ≥ α/2 (relative tolerance ≥ 1):** the criterion allows a tail of zero and is meaningless.
  Invalid input.

## 5. Evidence

Scratch prototypes, not in the repository. They draw lognormal (log standard deviation 0.5, 1,
1.5), Gamma (shape 0.25, γ = 4) and zero-inflated lognormal (5% nonzero, log standard deviation
0.75 and 1.25) data with equal means and run Welch's t at α = 0.05 two-sided. γ and τ come from the
closed forms: a 2·10⁷-row draw put the lognormal 1.5 skewness at 43.7 against the true 33.5.

### 5.1 Gong et al.'s example

For LN(0, 1), k = 5 and ε = 0.01, the formulas give N_min⁽¹⁾ = 8,757 and N_min⁽²⁾ = 6,051. The
paper prints 8,712 and 5,986. Rounding z or γ does not explain the gap (8,743–8,757). The paper may
have used estimated moments. Its own Table 1, at 10⁴ replicates, shows a right-tail deviation of
+0.0091 ± 0.0018 at N = 5,988 and +0.0106 ± 0.0019 at N = 9,504.

### 5.2 Accuracy at ε = 0.01, 1:4 split (20,000 replicates, Monte Carlo SE about 0.0011)

| Size | Worst per-tail deviation over the cells |
|---|---|
| N_min⁽¹⁾ | +0.0086 to +0.0094 (right tail), all within ε |
| N_min⁽²⁾ | +0.0117 to +0.0169, all over ε |

N_min⁽²⁾ is smaller than N_min⁽¹⁾ in every cell, as Gong et al. report (§4.2), and it misses the
criterion in every cell. Whether the second-order coefficient as printed is right is not settled;
FOE uses the first-order size (decision 2). With equal arms N_min⁽²⁾ comes from a₂ alone (7 to 133 in total), and Welch's test is
conservative at those sizes, so the tail requirement does not bind.

### 5.3 Accuracy at ε = 0.005, splits 1:4 and 1:9 (40,000 replicates, Monte Carlo SE about 0.0008)

At N_min⁽¹⁾ the worst deviation is +0.0071 (Gamma 0.25, 1:9). The zero-inflated lognormal at 1:4
gives +0.0070. That is about 1.4·ε. At ε = 0.01 the first-order size held. At 0.005, four times
the size, it misses by 40%. So the neglected terms do not shrink relative to ε as quickly as
first-order theory implies at these sizes. The size is not conservative, and the docs state
the measured excess (decision 2).

### 5.4 Skewness estimated from a history (1:4, ε = 0.01; ratio of the estimated to the true N_min⁽¹⁾)

| Distribution | True N_min⁽¹⁾ | History 10,000 | 100,000 | 1,000,000 |
|---|---|---|---|---|
| Lognormal 1.5, plug-in | 180,288 | 0.16 | 0.36 | 0.57 |
| Zero-inflated lognormal 1.25, plug-in | — | 0.22 | 0.40 | 0.58 |
| Lognormal 1.5, lognormal fit | 180,288 | 1.00 (10–90%: 0.90–1.14) | — | — |

The values are medians over repeated histories. The plug-in still understates the size by
40% at a million rows. A lognormal fit is accurate on lognormal data, but on such data FOE routes
to the lognormal test of means (C1.11, decision 5), not to Welch's test. A fit helps only where it
is not needed.

### 5.5 A convergence diagnostic

The diagnostic compares N_min⁽¹⁾ from the whole history with N_min⁽¹⁾ from its first tenth. If the
tail has been drawn, the ratio stays near 1; while it grows, the estimate is still climbing.
Measured medians were 1.0–1.2 for converged cells and 1.7–2.3 for unconverged ones. The 10%
quantile was 0.6–0.7, so one history can look converged when it is not. The ratio can inform the
user, but it cannot serve as a gate.

## 6. Output changes

- **New function** `calculate_tail_sample_size` in `foe/pretest/sample_size.py`.
  - Input: `skewness` or `history` (exactly one), `allocation` (challenger : control units, one
    value per challenger), `num_variants`, `alpha`, `alternative` and `tail_tolerance` (ε as a share
    of the nominal tail).
  - Output: `n_control`, `n_per_challenger`, `total_n`, `skewness_used`, `skewness_source`, the
    growth ratio when a history is given, and a conclusion.
- **`calculate_fixed_sample_size_continuous`:** an optional `allocation`, default 1. The current
  results do not change. An unequal split sizes the unpooled z-test with σ²/n_x + σ²/n_y.
- **Combined size:** when both functions get the same inputs, the conclusion states which one
  binds.
- **Changelog:** fragment `tail-sample-size.added.md`.
- **Unchanged:** no field changes in any analysis output, and `schema_version` stays.

## 7. Validation

- **Unit tests:**
  - the closed form of §3.3 against the general a₁ of §3.2;
  - symmetry in k and 1/k;
  - k = 1 and γ = 0;
  - the one-sample limit of §3.4;
  - invalid inputs.
- **Worked case:** Gong et al.'s LN(0, 1), k = 5 example cannot serve, since the printed sizes
  differ from the formula (§5.1). Kohavi et al.'s table (355·17.9² ≈ 114k) uses their rule, not
  this one. No published case matches; none is added.
- **R notebook 20 (base R):**
  - N_min⁽¹⁾ from its definition on a grid of γ, k, α and ε;
  - sample skewness on fixed vectors;
  - per-tail rejection rates of Welch's t at N_min⁽¹⁾ on R's own draws for a few cells.
- **Calibration slice:** cells at N_min⁽¹⁾ for lognormal 0.5 and 1, Gamma 0.25 and the
  zero-inflated lognormal, splits 1:4 and 1:9, ε = 0.01 and 0.005, with the per-tail deviation
  checked against ε plus the measured excess of §5.3. Cells sized for lognormal 1.5 need about
  180,000 rows; the grid keeps only cells whose 20,000 replicates run within minutes, timed on one
  cell before the full grid (decision 8).

## 8. Sources

- **Gong, Wang, Li, Ma, Li & He (2025)**, *Beyond normality: reliable A/B testing with non-Gaussian
  data*, arXiv:2510.23666 (v1, CC BY 4.0). Tier 1. Eq. (1), Theorems 1–3, §4.2, eq. (5)–(6), Table
  1 and §5.1 were read in the PDF.
- **Kohavi, Deng, Longbotham & Xu (2014)**, *Seven rules of thumb for web site experimenters*, KDD
  (authors' copy, corrected January 2015). Rule 7 and its table, used as a cross-check (§3.4).
- **Boos & Hughes-Oliver (2000)**, *How large does n have to be for Z and t intervals?*, The
  American Statistician 54(2). Origin of Kohavi et al.'s rule. Paywalled; attribution only.
- **Bahadur & Savage (1956)**, as in the C1.11 note (§3.3): the limit applies to the history too.

## 9. What this does not fix

The heavy-tail cells of `HEAVY_TAILS` stay: the tests are unchanged, and this item only plans the
size. The docs say what was measured: with equal arms the first-order term vanishes; with
unequal arms the planner needs the skewness, and a history may understate it.

## 10. Decisions

Each decision states what was chosen and why; the alternative follows.

1. **Scope: unequal allocation.** The tail size binds only when arms differ in size (§3.3). Add
   `allocation` to the continuous planner (§6). Alternative: keep equal arms only and document
   that the tail term vanishes, with no new function. That is the cheapest option, and it leaves
   planned unequal splits unsized.
2. **First-order size N_min⁽¹⁾.** N_min⁽²⁾ missed ε in every cell (§5.2). N_min⁽¹⁾ held at
   ε = 0.01 and exceeded ε by up to 40% at 0.005 (§5.3); the docs state that. Alternatives:
   - investigate the second-order coefficient first, holding this item until then;
   - multiply N_min⁽¹⁾ by a factor measured on the grid. That would be a number fitted to these
     distributions, close to a bound set in advance.
3. **ε relative to the nominal tail.** `tail_tolerance` is ε/(α/2), default 0.2. Kohavi et al.'s
   band of 0.02–0.03 around 0.025 is the same 20%. Alternatives:
   - an absolute ε, as Gong et al. use (0.01). At α = 0.01 that allows a tail of 0.015 against 0.005;
   - no default, so the caller must choose.
4. **Skewness: user-supplied or plug-in from a history.** With a history, the planner reports the
   estimate, says that for heavy tails it is a lower bound (§5.4), and reports the growth ratio of
   §5.5 as information, not as a gate. Alternatives:
   - plug-in only;
   - user-supplied only, which keeps rows out of the planner;
   - add a lognormal fit, which is accurate only where Welch's test is not the route (§5.4).
5. **One-sided tests use |a₁| with z_{1−α}** (§3.5), whatever the direction. Alternative: size
   only when the tested tail is anti-conservative. The other direction costs power, not level.
6. **Several challengers:** per-comparison z from `get_z_alpha`, ε relative to that tail, and the
   largest control size over the comparisons (§3.5).
7. **API:** a separate `calculate_tail_sample_size`, plus `allocation` in the existing planner
   (§6). Alternative: a `skewness=` / `history=` option on `calculate_fixed_sample_size_continuous`
   that returns max(n_power, n_tail) and says which one binds. That gives one call but mixes two
   criteria in one function.
8. **Validation:** R notebook 20, plus a calibration slice limited to cells that run within
   minutes (§7). Alternative: no calibration slice, with the evidence of §5 kept in this
   note.
