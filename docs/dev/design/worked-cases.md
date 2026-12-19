# Worked case library (roadmap item C1.6)

Status: **implemented 2026-12-19**; decisions in §9. Settled during implementation:

- **Where the cases live.** `tests/worked_cases/`, nine modules `test_case_<source>.py` (14
  tests, 32 with their parameters, about 2 s in the default suite), shared helpers in
  `_cases.py` (`half_unit`, `read_rows`), data in `tests/worked_cases/data/` (`gear.txt`,
  `auto83b.txt`: the NIST files' values in two columns under a header with the citation and the
  credit line). `tests/test_worked_cases_page.py` checks that `docs/worked-cases.md` names every
  case test once and nothing else.
- **Through the public engine where it reports the value.** Kruskal–Wallis and Levene's W run
  through `ContinuousMetricEngine.run_comparison_suite` (the 19-row firm data take the rank-test
  route; the gear data report `levene_stat`); Tukey through `ContinuousMetricEngine.tukey_hsd`;
  the sample size through `PretestEngine.calculate_fixed_sample_size`; the SRM check through
  `SRMEngine.calculate_chi_squared`. ANOVA and Welch's test from summaries use `foe.stats.oneway`,
  which the engine calls.
- **The exact value for Levene's test** is computed in the test itself, in rational arithmetic
  on the file's decimal values; FOE matches it to 1e-12 relative, and the test also pins the
  printed value's difference (7.7e-6).
- **Two tolerances that are not the printed digits**, both carried over from the moved tests and
  stated on the docs page: Reboussin et al.'s tables to 2e-4 (their integration is coarser than
  FOE's converged boundaries, up to 1.2e-4 apart), and Krishnamoorthy & Mathew's limits to the
  Monte Carlo error of FOE's fixed-seed draws.
- **`ols_hc3`** scales columns longer than 1e-15 of the longest; shorter ones stay unscaled and
  so are still treated as zero, as before. Two regression tests check the coefficients against
  exact rational least squares: a quadratic with x up to 3·10⁶ (more than 11 digits; about 6
  before) and a column 3·10⁻¹⁵ the size of the intercept (kept; dropped before). Lin calibration
  rerun: 496 passed, the expected failures unchanged in kind; R notebooks 01 (312 of 312), 14
  (232 of 232) and 17 (291 of 291) pass.

## 1. Goal

The calibration suite (C1.3) checks error rates over a grid, the property tests (C1.4) check
that equivalent questions get the same answer, and the R notebooks check FOE against an
independent implementation. None of them checks FOE against numbers someone else published for
a stated data set. C1.6 adds that: published examples from textbooks, papers and technical
publications, run through FOE's own functions, each held to a tolerance set by the source's
printed digits.

A worked case catches what the other checks cannot: a convention that differs from the one the
literature uses (a tie correction, a sign, the order of a difference), a formula that is
self-consistent but not the published one, and a source that rounds.

C1.6 computes no new statistic. Where a case fails, the cause is recorded and fixed if small
(decision 5), or becomes a roadmap item.

## 2. Today

Five published cases already sit in the unit tests, each added with the item that needed it:

| Source | What | Test |
|---|---|---|
| Reboussin, DeMets, Kim & Lan (1996), boundary tables | Group-sequential boundaries, O'Brien–Fleming-type and Pocock-type, to 2e-4 | `tests/test_gsd_boundaries.py::test_published_tables` |
| Laud (2017), Table 2 | Skewness-corrected score intervals for the difference and the ratio, 3 tables (6 intervals), to 3 decimals | `tests/test_score_intervals.py` |
| Agresti & Min (2001), Table 3 | Exact unconditional score interval for the difference, n₁ = n₂ = 10 | `tests/test_exact_unconditional.py` |
| Zou & Donner (2008), §3.1 | MOVER interval for the ratio, 6/22 against 112/841 | `tests/test_relative_intervals.py` |
| Krishnamoorthy & Mathew (2003), §2.1 | Lognormal mean: generalized upper limits for n = 3, 5, 10 | `tests/test_lognormal_means.py` |

The derivation notes also carry hand-computed worked cases (for example the two-proportion note,
§5). Those check FOE against the note's own arithmetic, not against a published value, and stay
where they are.

## 3. What counts as a worked case

- **Published, with its data.** The source prints the input (counts, summary statistics, or the
  data values or a file) and the result. A result without its data (a simulation summary, a
  figure) is not a case.
- **Readable under the two-tier rule.** The source is read in an open, authorized copy (tier 1).
  A value read only through a summary, or from a figure, does not count until it is read in the
  source. Copies on personal mirrors are not used.
- **Usable under its licence.** A case takes the source's numbers (inputs and results) with a
  citation, never its text. A source whose terms forbid this use is not used (§7).
- **The same method.** The case checks a FOE function that computes what the source computes.
  Where the source uses a different convention for the same quantity (§5.2), the case states the
  conversion and checks FOE's value against the converted one; where it uses a different
  method, it is not a case (§4.3).
- **Tolerance from the source** (decision 3): half a unit in the last printed digit. A bound
  ("less than 1 in 500,000") is checked as a bound. Where the printed value disagrees with exact
  arithmetic on the source's own data, the case is checked against the exact value and the
  difference is recorded with the case (§5.3); the tolerance is never widened to cover it.

## 4. Cases

Each was run through FOE in a prototype (scratch scripts, not in the repository).

### 4.1 NIST/SEMATECH e-Handbook of Statistical Methods

A NIST technical publication; NIST grants the right to reprint its works with a citation and a
credit line (§7). The data are printed on the pages or in small files.

| Section | Data | Published | FOE | Function |
|---|---|---|---|---|
| 7.4.3.3, one-way ANOVA | 3 levels × 5, inline | F = 9.59, p = 0.00325; SS 27.897, 17.452 | F = 9.5911, p = 0.00325; SS 27.897, 17.452 | `foe.stats.oneway.anova` |
| 7.4.3.6, one-way ANOVA | 4 levels × 5, inline | F = 9.724; SS 38.820, 21.292 | F = 9.7238; SS 38.820, 21.292 | `oneway.anova` |
| 7.4.7.1, Tukey's method | the same 4 × 5 | six 95% simultaneous intervals, 2 decimals | all six equal (three mirrored, §5.2) | `foe.continuous.posthoc.tukey_hsd` |
| 7.4.1, Kruskal–Wallis | 4 firms, n = 4, 5, 5, 5, inline | H = 13.678 (no tie correction) | H = 13.6904 with the tie correction; 13.678 / (1 − 6/6840) = 13.6900 (§5.2) | the continuous engine's rank test |
| 1.3.5.10, Levene's test (median) | `GEAR.DAT`, 10 batches × 10 | W = 1.705910 | W = 1.705918; exact arithmetic gives 1.7059177 (§5.3) | the continuous engine's variance check |
| 1.3.5.3, two-sample t (pooled) | `AUTO83B.DAT`, 249 and 79 | T = −12.62059, df 326 | √F = 12.620591, df 326 (ANOVA with two groups: F = T²) | `oneway.anova` |

Not usable from the e-Handbook: the chi-square goodness-of-fit examples (simulated data not
given), the two-proportion section (no worked large-sample test; the Fisher example is a
conditional test FOE does not report), and the sample-size examples (§7.2.2.2 and §7.2.4.2 size a
one-sample test; FOE's planners size two-sample tests).

### 4.2 Papers

| Source | Data | Published | FOE | Function |
|---|---|---|---|---|
| Delacre, Leys, Mora & Lakens (2019), *Taking parametric assumptions seriously: arguments for the use of Welch's F-test instead of the classical F-test in one-way ANOVA*, International Review of Social Psychology 32(1), supplementary Appendix 1 | 3 groups: n 41, 21, 31; means 24, 23, 27; variances 81.75, 10.07, 38.40 | W ≈ 4.61, df 2 and 59.32 | W = 4.6071, df 2 and 59.3185 | `foe.stats.oneway.welch_from_summaries` (Welch's ANOVA) |
| Kim (2016), *Sample size calculation 2. Comparison of two independent proportions*, Restorative Dentistry & Endodontics 41(2), §2.1 | p₁ = 0.2, p₂ = 0.3, two-sided α = 0.05, power 0.8, equal arms | about 291 a group (290.08 with z rounded to 1.96 and 0.84) | 291 | `foe.pretest.calculate_fixed_sample_size` (unpooled variance in both terms, as Kim's formula) |
| Fabijan, Gupchup, Gupta, Omhover, Qin, Vermeer & Dmitriev (2019), *Diagnosing sample ratio mismatch in online controlled experiments*, KDD, §1 | 821,588 against 815,482 users, expected 50/50 | probability by chance below 1 in 500,000 | p = 1.82·10⁻⁶ (below 2·10⁻⁶) | `SRMEngine.calculate_chi_squared` |
| The five of §2 | | | | move to the library (decision 2) |

Kim's two-sided α and power give the published n with FOE's exact normal quantiles as well
(290.4, rounded up to 291), so the case does not depend on the source's rounded z values.

### 4.3 Sources read that give no case

| Source | Why not |
|---|---|
| Fay & Hunsberger (2021), Statistics Surveys 15 (arXiv:1904.05416) | Its interval for 5/9 against 7/7 inverts a two-sided exact score test (0.005, 0.749); FOE's exact interval puts α/2 in each tail (−0.018, 0.789), and the score variant is not named. |
| Gronau, Raj K. N. & Wagenmakers (2021), JSS (arXiv:1905.02068) | Bayes factors under a prior on the log odds ratio; FOE reports P(beat control) under a prior on the log lift. |
| Hawila & Berg (2021), arXiv:2104.04660 | Worked p-values for a non-inferiority margin FOE does not test, read only in summary. |
| Lin (2013), arXiv:1208.2301v2, §7 | The reanalysis's data are not in the paper. |
| Johari, Pekelis & Walsh, arXiv:1512.04922 | No worked numbers. |
| Lewis (2023), arXiv:2303.01040 | No boundary table; its example adds a futility bound FOE does not have. |
| Lee & Lee (2018), Korean J Anesthesiol 71(5) | Games-Howell and Tukey described in prose; the only example is an image without its data. |
| Lydersen, Fagerland & Laake (2009), Stat Med 28 | Boschloo p-values on worked tables, but no authorized open copy found. |
| Cook (2005), *Exact calculation of beta inequalities*, MD Anderson technical report | P(X > Y) for two Beta variables; FOE has no public function for it (its Bayesian engine uses a lift prior). |
| OpenStax, *Introductory Statistics 2e* | Excluded by its terms (§7). |
| NIST Statistical Reference Datasets | Dropped from this phase (decision 4); the prototype's findings are in §5.4. |

## 5. What the prototype found

### 5.1 Every usable case matches

All nine new cases of §4.1 and §4.2 agree with FOE within half a unit of the printed digit, after
the conventions of §5.2 and the exact value of §5.3.

### 5.2 Conventions

Kruskal–Wallis: NIST prints H without the correction for ties; FOE corrects it (one pair of
tied values: C = 1 − 6/6840). The case checks FOE's H against the published H divided by C.
Tukey: FOE reports the later group minus the earlier; the case mirrors the published intervals
where the order differs. Two-sample t: FOE has no pooled t of its own; the one-way ANOVA on two
groups gives F = T², so the case checks √F and the df.

### 5.3 A source that rounds

Levene's W on `GEAR.DAT` is printed as 1.705910; exact arithmetic on the file gives 1.7059177,
which FOE matches (1.705918). The printed value is off in the sixth decimal, probably from
single-precision output. The case checks the exact value and records the difference.

### 5.4 Least squares on badly scaled columns

The NIST reference data sets (read, not used in this phase) showed two things. FOE's one-way
ANOVA matches their certified values to the limit set by storing the inputs as float64 (an exact
rational computation on the rounded inputs agrees digit for digit), on all eleven ANOVA sets;
the centring of C1.4 does what it should. And `ols_hc3` takes the SVD of X as given: when the
columns differ in scale by many orders (1, x ≈ 10⁶, x² ≈ 10¹³), digits are lost (6.2 correct
digits where the inputs allow 13.5) and, past the cut-off `_RCOND = 1e-15`, a column is dropped
without notice (a degree-10 polynomial fit at rank 10 of 11, coefficients wrong in every digit).
Scaling each column to unit length before the SVD, and back afterwards, gives 13.0 digits and
full rank.

Lin's adjustment centres its covariates and outcome (C1.4), so its design matrix is far better
conditioned: with a covariate around 10⁶ (400 rows, 20 draws) its treatment coefficient agrees
with a scaled solve to 11 digits. The fix still removes a silent rank drop (decision 5). Its
regression test uses a constructed design with the same scale spread, checked against exact
rational arithmetic.

## 6. Engines without a published case

| Engine | What checks it now |
|---|---|
| Boschloo's p-value (no authorized open source with a worked table) | R notebooks 11 and 16; Agresti & Min Table 3 covers the interval |
| Bayesian engine (published examples use other priors or Bayes factors) | R notebooks 03, 15, 18; calibration (C1.3, C1.7) |
| mSPRT (no worked numbers in the source) | Calibration (C1.3) |
| Games-Howell, Gamma and count routes, lognormal test of two means | R notebooks 04, 12 |
| Lin's adjustment (data of the published reanalysis not given) | R notebooks 14, 17 |
| Interaction, continuous planners, forecasting | R notebooks 05 and 07; property tests |

When a later derivation note finds a worked example in its sources, the case joins the library
with that item.

## 7. Data and licences

- **e-Handbook.** NIST's statement for its technical series grants "the non-exclusive,
  perpetual, paid-up, royalty-free, worldwide right to reprint" with the recommended citation
  followed by "Republished courtesy of the National Institute of Standards and Technology." The
  inline data (at most 20 values a case) go into the test module; `GEAR.DAT` (100 values) and
  `AUTO83B.DAT` (328 values) into `tests/worked_cases/data/`, each with the citation and credit
  line in a header comment. `AUTO83B.DAT` is the 1983 ASA data exposition's EPA mileage data,
  republished by NIST.
- **Papers.** A case enters the published inputs and results as numbers with a citation, as the
  existing cases do, whatever the paper's licence (Delacre et al.: CC BY 4.0; Kim: CC BY-NC 3.0;
  Fabijan et al.: ACM, author-held copyright). No text, table layout or figure is reproduced.
- **Excluded.** OpenStax's *Introductory Statistics 2e* is CC BY-NC-SA, and its terms forbid
  use with generative AI without OpenStax's written permission; it is not used. The NIST
  Statistical Reference Datasets are NIST Standard Reference Data, whose terms grant no right to
  redistribute; they are left out of this phase (decision 4).

## 8. Code and tests

- `tests/worked_cases/`, one module per source: `test_case_nist_handbook.py`,
  `test_case_delacre_2019.py`, `test_case_kim_2016.py`, `test_case_fabijan_2019.py`,
  `test_case_reboussin_1996.py`, `test_case_laud_2017.py`, `test_case_agresti_min_2001.py`,
  `test_case_zou_donner_2008.py`, `test_case_krishnamoorthy_mathew_2003.py`. The `test_case_`
  prefix keeps names apart from the unit tests. Each test's docstring names the section, table
  or page and the tolerance's origin.
- The five existing published checks move into these modules (decision 2); the unit modules keep
  their own engine tests.
- `docs/worked-cases.md`, next to `docs/risk-flags.md`: one row per case (source, tier,
  function, published value, FOE's value, tolerance), checked by a test against the modules
  (decision 6).
- `ols_hc3` scales its columns before the SVD (decision 5), with a regression test in
  `tests/test_stats_regression.py`.
- Runtime: under 2 seconds, default suite.
- Release: fragment `least-squares-scaling.fixed.md` for the `ols_hc3` change; the tests need
  none.

## 9. Decisions

Each decision states what was chosen and why; the alternative follows.

1. **Scope**: the e-Handbook cases of §4.1, the papers of §4.2 and the five existing cases,
   after a wider search (§4.3); the engines of §6 join as later notes find cases. A broader
   search covers more engines now. Alternative: only the first-round e-Handbook cases.
2. **The existing published checks move into `tests/worked_cases/`**, so one place lists every
   published value FOE is held to. Alternative: leave them in their unit modules and only list
   them on the docs page.
3. **Tolerance**: half a unit in the last printed digit; a bound as a bound; a printed value
   that exact arithmetic contradicts is replaced by the exact value and the difference recorded
   (§5.3). The tolerance follows what the source can support and is never widened to make a case
   pass. Alternative: one relative tolerance (1e-4) for printed values.
4. **The NIST Statistical Reference Datasets are left out of this phase**: their terms grant no
   right to redistribute, and other sources are to be found. The ANOVA and least-squares findings
   they gave stay recorded (§5.4). Alternative: ask NIST for permission and include them.
5. **`ols_hc3` scales its columns before the SVD** and before the rank cut-off, in C1.6: a small
   change that removes a silent rank drop and the loss of digits on badly scaled designs.
   Alternative: record §5.4 and open a separate roadmap item.
6. **A docs page of cases** (`docs/worked-cases.md`), checked against the modules, so users
   can see what FOE is held to; A10 links it. Alternative: the list only in this note.
