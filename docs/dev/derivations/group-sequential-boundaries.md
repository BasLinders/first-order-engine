# Group-sequential boundaries (roadmap item C1.8)

Status: **implemented.** The maintainer signed off on 2026-12-13 with the recommendation for
each decision in §9, except two: decision 2 adds one-sided tests (`greater` / `less`), and
decision 6 uses base R as the oracle. The method is checked at tier 2 (§8). Settled during
implementation:

- Information for two samples is n_var·n_ctrl / (n_var + n_ctrl), the inverse of the variance
  factor of the difference, not the total visitors (§3.1); with equal arms the two are
  proportional. The spending time stays visitors / `max_visitors`.
- A row is a new look only when its information has grown by at least 0.1% since the last look
  (§4). A smaller step adds almost nothing and would need a very fine integration grid.
- After the test stops (a crossing or the final look), later rows repeat that look's boundary,
  alpha spent and status.
- The published tables come from a trapezoidal-rule program and differ from the converged values
  by up to 1.2e-4 (§7).

## 1. Audit: what `GSDEngine` does today

`GSDEngine.process_test_trajectory` (`foe/sequential/gsd_engine.py`) takes cumulative counts per
date, one row per date and variant, and for every row computes:

- the information fraction `info_fraction_t = min(visitors / max_visitors, 1)` (both arms together
  in the two-sample case);
- a pooled two-proportion z-score;
- `alpha_spent = α*(t)`, the spending function at that look;
- `marginal_z_bound = Φ⁻¹(1 − α*(t)/2)`;
- `status = "significant"` when |z| ≥ `marginal_z_bound`, else `cap_reached` or `continue`.

Four defects:

1. **Each look is tested at the cumulative alpha spent so far.** A correct boundary spends only the
   increment α*(t_k) − α*(t_{k−1}), given that no earlier look crossed. Testing every look at the
   cumulative level counts the early alpha again at every later look. Under the null, with alpha =
   0.05 two-sided and the engine's own spending functions (Brownian motion; 400,000 paths, 200,000
   for 28 looks):

   | Looks (equally spaced) | O'Brien–Fleming-type (as in FOE) | Pocock-type |
   |---|---|---|
   | 2 | 5.1% | 6.8% |
   | 4 | 5.9% | 9.0% |
   | 10 | 6.9% | 12.0% |
   | 28 (daily, four weeks) | 7.9% | 14.9% |

   Every row is a look, so a test with daily data is in the last row.
2. **The two-sided O'Brien–Fleming-type function is not the published one.** FOE spends
   α*(t) = 2 − 2Φ(z_{α/2}/√t) over both sides together. That is Lan and DeMets' function for a
   *one-sided* test at level α (Kim & Tsiatis 2020, p. 231: "For a one-tailed Pocock (1977) and
   O'Brien and Fleming (1979) procedures, …"). For a two-sided symmetric test it is applied per
   side at α/2, which spends 2·[2 − 2Φ(z_{α/4}/√t)] in total. Both reach α at t = 1, but FOE spends
   more early (0.0056 against 0.0031 at t = 0.5), and its boundaries match no published table. The
   Pocock-type function is linear in α, so both forms agree for it.
3. **No correction across challengers.** Each challenger is tested at the full α. With three
   challengers sharing one control and correct boundaries, the family-wise false-positive rate is
   12.4% (5 looks, 200,000 paths). The fixed-horizon engine applies Šidák and the sequential engine
   Bonferroni; the group-sequential engine applies nothing.
4. **No tests.** No test in `tests/` imports `GSDEngine`, and `r_validation/README.md` lists it as
   not covered.

Two smaller points, not defects of the boundary: `status` is recomputed independently at every
row, so a look after a crossing can go back to `continue`; and `significant` does not say in which
direction. §6 and decision 4 handle the first; the second waits for C1.7(b) and A4a.

## 2. The test

H₀: p_var = p_ctrl (two-sample) or p_var = p₀ (one-sample, `baseline_cr`), two-sided, at overall
level α. The statistic at look k is today's z-score Z_k. Nothing about the statistic changes; only
the critical values c_k and the decision do.

## 3. Method

### 3.1 Canonical joint distribution

Under H₀, with information I_k at look k, (Z_1, …, Z_K) is multivariate normal with mean 0, unit
variances and

  Cov(Z_j, Z_k) = √(I_j / I_k), j ≤ k.

Kim & Tsiatis (2020), eq. (5.3); Lewis (2023), eq. (8). Equivalently, the score S_k = Z_k √I_k has
independent increments with Var(S_k − S_{k−1}) = I_k − I_{k−1} (Kim & Tsiatis 2020, §2.3;
Reboussin et al. 1996, appendix, in the Brownian-motion form W(t)). For two proportions
under H₀, Var(p̂_var − p̂_ctrl) = p(1 − p)(1/n_var + 1/n_ctrl), so FOE takes
I_k = n_var·n_ctrl / (n_var + n_ctrl) at look k (n_var for one sample); the constant p(1 − p)
cancels. With equal arms this is proportional to the total visitors.

### 3.2 Boundary at each look (error spending)

With a spending function α*(t), nondecreasing, α*(0) = 0 and α*(1) = α, the two-sided symmetric
boundary c_k solves

  P(|Z_1| < c_1, …, |Z_{k−1}| < c_{k−1}, |Z_k| ≥ c_k) = α*(t_k) − α*(t_{k−1}),

with t_0 = 0. Kim & Tsiatis (2020), eq. (5.2); Lewis (2023), eqs. (17)–(18) for two looks;
Reboussin et al. (1996), §2. At the first look this is c_1 = Φ⁻¹(1 − α*(t_1)/2), today's value; the
looks after it differ.

### 3.3 Spending functions

For a one-sided test at level a (Kim & Tsiatis 2020, p. 231; Reboussin et al. 1996, appendix):

- O'Brien–Fleming-type: α*_OF(t; a) = 2 − 2Φ(z_{a/2} / √t)
- Pocock-type: α*_P(t; a) = a · log(1 + (e − 1) t)

A two-sided symmetric test at level α spends α*(t; α/2) on each side, 2·α*(t; α/2) in total. For
Pocock-type that equals today's α·log(1 + (e − 1)t); for O'Brien–Fleming-type it replaces today's
function (defect 2).

### 3.4 Computation

The probability in §3.2 is computed by the recursion of Armitage, McPherson & Rowe (1969), as given
in Kim & Tsiatis (2020), eqs. (2.1)–(2.2), and in Reboussin et al. (1996), appendix. On the score
scale, with σ_k² = I_k − I_{k−1} and b_k = c_k √I_k:

  f_1(s) = φ(s / √I_1) / √I_1,
  f_k(s) = ∫_{−b_{k−1}}^{b_{k−1}} f_{k−1}(u) φ((s − u) / σ_k) / σ_k du,

  exit probability at look k = ∫_{−b_{k−1}}^{b_{k−1}} f_{k−1}(u) [Φ((−b_k − u)/σ_k) + 1 − Φ((b_k − u)/σ_k)] du.

Each c_k is found by one-dimensional root finding on the exit probability (it decreases in c_k),
then f_k is evaluated on a grid over (−b_k, b_k) for the next look. Integration by Simpson's rule
(Kim & Tsiatis 2020, p. 229, name it) on a grid whose spacing is a fixed fraction of σ_k, so that a
small increment gets a fine grid (Reboussin et al. 1996, appendix, do the same with the
trapezoidal rule). The grid fraction is set by the published tables (§7), not by hand.

Code: a new primitive `foe/stats/group_sequential.py` (`ndtr` / `ndtri` from `scipy.special`,
root finding from `scipy.optimize`, both already allowed there by the dependency-boundary test).
No new dependency. `GSDEngine` calls it.

## 4. Looks and information

- **Every row is a look**, as today: the engine sets a status on every row, so every row must have
  a boundary that accounts for all earlier rows. Exception: a row whose information has grown by
  less than 0.1% since the last look repeats that look's values (it adds almost nothing, and a
  tiny increment needs a very fine grid).
- **Spending time and information are separate.** The spending function takes
  t_k = min(n_k / `max_visitors`, 1); the covariance in §3.1 uses the actual n_k. This matters
  only past the cap and keeps the recursion exact when the planned and actual sizes differ.
- **A row with no new visitors** (n_k = n_{k−1}) is not a new look: Z is unchanged, nothing is
  spent, and it keeps the previous row's boundary and status.
- **The final look** is the first row with t_k = 1: it spends everything left, so the overall level
  is exactly α. Rows after it (visitors beyond `max_visitors`) have no alpha left; they keep the
  final look's boundary and status, with `status = cap_reached` when the final look did not
  cross (decision 3). Cumulative counts that decrease raise `ValueError`.
- **Stopping is final:** once a look crosses, later rows keep `significant` and that look's
  boundary (decision 4).
- **One-sided tests** (`alternative = greater / less`): the one-sided spending function at α, a
  single boundary c_k, rejection when Z_k ≥ c_k (`greater`) or Z_k ≤ −c_k (`less`). The
  recursion's continuation region is (−∞, b_k), cut at 8 standard deviations.
- **Extreme boundaries:** an increment below 1e-12 (early O'Brien–Fleming-type looks) gives
  c_k = +∞ (nothing can cross), instead of a root-finding failure.

## 5. More than one challenger

Each challenger is tested at the Šidák-adjusted level 1 − (1 − α)^{1/m} for m challengers, as in the
fixed-horizon engine (`apply_sidak`), and its boundaries are computed at that level. Šidák assumes
independence; challengers sharing a control are positively correlated, so it is conservative,
as it is in the fixed-horizon engine today (C2.1 replaces it with Dunnett in both). Decision 5.

## 6. Output (2.4.0)

The DataFrame keeps its columns, so the change is not breaking; its values change:

- `marginal_z_bound`: the boundary c_k of §3.2 (from the second look on; and at every look for
  O'Brien–Fleming-type, defect 2). FOE 3.0 (A4a) renames it `z_bound`, and `info_fraction_t`
  `information_fraction`, on the `GroupSequentialLook` model that replaces the DataFrame.
- `alpha_spent`: the cumulative α*(t_k), as now, with the corrected O'Brien–Fleming-type function
  and the Šidák level.
- `status`: the same values, decided on c_k, and final once crossed.
- No new column. The Šidák level is stated in the docstring, and echoed in `analysis_settings` once
  A4a turns the trajectory into a model.

Changelog: a `fixed` fragment, since the same call gives different numbers ("re-run
group-sequential analyses: earlier releases overstated significance").

## 7. Validation plan

Done: `tests/test_gsd_boundaries.py` (45 tests) and `r_validation/09_group_sequential_boundaries.ipynb`
(117 checks, base R only).

- **Published values** (worked cases, C1.6): every table in Reboussin et al. (1996), to 2e-4:
  two-sided O'Brien–Fleming-type, 5 equal looks (4.8769, 3.3569, 2.6803, 2.2898, 2.0310); 4 unequal
  looks at (0.1, 0.4, 0.75, 1) (6.9914, 3.3569, 2.3449, 2.0125); 3 equal looks (3.7103, 2.5114,
  1.9930); one-sided Pocock-type, 5 equal looks (2.1762, 2.1437, 2.1132, 2.0895, 2.0709); and
  α·t at (0.2292, 0.3333) (2.5284, 2.6098). Converged values differ by up to 1.2e-4 (for
  example 3.35701 against 3.3569); the published program used the trapezoidal rule. FOE's grid
  (step 0.1 of the increment's standard deviation, Simpson's rule) agrees with a 20 times finer
  grid to 1e-5.
  The one-sided tables need a one-sided mode in the primitive; the engine itself stays two-sided.
- **Independent oracles:** in base R, each boundary solved with `uniroot` on the exit probability
  from nested adaptive quadrature of the conditional normal densities (up to three looks, equal
  and unequal information, both spending functions, one- and two-sided, and the engine from
  counts with unequal arms and two challengers): largest difference 1.3e-7. In Python, the exit
  probabilities by direct multivariate-normal integration of §3.1, to 1e-5.
- **Calibration entry** (C1.3): simulated binomial A/B tests under the null with 4, 10 and 28
  looks, both spending functions; false-positive rate within 4 Monte Carlo standard errors of α,
  in Python and in R (`rnorm` and `rbinom`): observed 4.90%–5.06%.
- **Engine tests** (none exist today): zero-increment rows, the cap, overrun rows, sticky status,
  one-sample mode, the Šidák level, and an empty or control-less input (today's behaviour kept).
- **Performance:** 100 looks in 0.25 s per challenger.

## 8. Checked against the literature

| Part | Sources | Tier |
|---|---|---|
| Joint distribution (§3.1), boundary equation (§3.2) | Kim & Tsiatis (2020) eqs. (5.2)–(5.3); Lewis (2023) eqs. (8), (17)–(18); Reboussin et al. (1996) | 2 (Lewis shares no author with the other two) |
| Recursion (§3.4) | Kim & Tsiatis (2020) eqs. (2.1)–(2.2); Reboussin et al. (1996), appendix | 2, with a caveat: KyungMann Kim co-wrote both. Checked independently by multivariate-normal integration and by simulation (§7) |
| Spending functions (§3.3) | Kim & Tsiatis (2020) p. 231; Reboussin et al. (1996), appendix | 2, same caveat; the published tables in Reboussin et al. confirm the per-side form numerically |
| Original papers | Lan & DeMets (1983), Biometrika 70(3); Armitage, McPherson & Rowe (1969), JRSS A 132(2) | Paywalled; not read |

Clean room: Reboussin et al. (1996) is the documentation of a program and contains listings of
its code. Only its mathematics and its published tables are used; no code from it enters FOE.

Open copies:

- Kim & Tsiatis (2020), *Independent increments in group sequential tests: a review*, SORT 44(2),
  223–264, doi:10.2436/20.8080.02.101. Open access (journal site).
- Reboussin, DeMets, Kim & Lan (1996), *Programs for computing group sequential boundaries using
  the Lan-DeMets method*, version 2, Department of Biostatistics, University of Wisconsin-Madison
  (an update of Technical Report 60, 1992). Open (department site).
- Lewis (2023), *An introduction to group sequential methods: planning and multi-aspect
  optimization*, arXiv:2303.01040. Open.

## 9. Decisions from the maintainer

Signed off on 2026-12-13. The original recommendations, with the outcome:

1. **Fix the boundary** as in §3.2–§3.4. Recommended. There is no alternative that keeps the
   method valid; the only choice is how (decisions 2–6).
2. **O'Brien–Fleming-type function.** Recommended: the published two-sided form, per side at α/2
   (§3.3). It changes the first look's boundary too, and makes FOE match the published tables.
   Alternative: keep FOE's function (still a valid spending function once the boundary is fixed),
   but then no published table checks it. **Agreed, and extended:** one-sided tests
   (`alternative = greater / less`), since most experiments ask only whether the variant is
   better.
3. **Rows past the cap.** Recommended: the first row at t = 1 is the final look; later rows keep
   its boundary and status (§4). Alternative: let later rows re-test with no alpha (they can never
   cross), which shows the same thing less clearly.
4. **Stopping is final.** Recommended: after a crossing, later rows keep `significant`.
   Alternative: keep recomputing each row, which lets a crossed test fall back to `continue`, the
   flip-flopping the method is meant to prevent. (A6 makes this hold across calls.)
5. **Correction across challengers.** Recommended: Šidák, as in the fixed-horizon engine (§5).
   Alternatives: Bonferroni, as in the sequential engine (slightly more conservative); or none, and
   a flag.
6. **Oracle.** Recommended: published tables plus a Python multivariate-normal oracle, since R on
   this machine has no package for it and packages are not installed without asking. Alternative:
   also an R notebook with an R package for group-sequential boundaries, once you install one.
   **Changed:** a base R notebook, which the maintainer considers stronger evidence than a
   package; the Python multivariate-normal check stays as a test.
7. **Release.** Recommended: 2.4.0 with a `fixed` fragment, before A4 (as agreed). The A4a
   trajectory model then takes these fields.
