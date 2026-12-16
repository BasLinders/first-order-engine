# Calibrated statements (roadmap item C1.7)

Status: **implemented 2026-12-16**; decisions in §9. Settled during implementation:

- **Shared formats.** `foe/core/wording.py`: `fmt_probability` ("> 99.9%", "< 0.1%") and
  `fmt_p_value` ("p = 0.0123", "p < 0.0001"), used by the Bayesian, continuous, behavioural,
  interaction and SRM texts.
- **New optional arguments**, so the texts can quote their fields: `ci_diff` and `alpha` of
  `generate_conclusion_statement` (z-test) and of `BoschlooEngine.generate_conclusion_statement`,
  `num_challengers` of the two Bayesian generators, `p_label` of
  `generate_interaction_conclusion` ("q" on the pairwise screen, which tests the
  Benjamini-Hochberg value). The engines pass them.
- **Two more texts that contradicted their fields**, fixed with the `LESS` text: the continuous
  monetary text wrote a loss as "a loss of -5,000", and the frequentist monetary text for a
  non-significant result said its range "includes no impact at all, or a loss" whatever the range
  was. The zero guard of §6.4 applies to every alternative, before the one-sided branches.
- **Forecast texts** say that their totals are sums of the per-period forecasts and that the
  intervals are per period.
- **Calibration**: `test_bayesian_reliability` (§4; 108 gated bins, the largest deviation 2.5
  standard errors; reference worlds as in §3.2, reports of 95% or more right in 66% at τ 0.02 and
  5,000 visitors; about 40 s with 8 workers); the claim ids of `test_bayesian_rules` renamed to the
  new labels, and its monetary reference rows count the two bands (calibration note §10.8).
- **R notebook 19** (38 checks, about 3 minutes): the exact probability on a midpoint grid whose
  $t$ axis has a cell edge at 0 (without it the indicator $t > 0$ left a first-order error of up to
  0.007 at 400 points); the engine is compared with R on every one of R's data sets within 5
  standard errors, the binomial one at R's value when every draw falls on one side.
- **Statement tests**: `tests/test_conclusion_statements.py`, 42 tests in about 3 s.

C1.7 has two parts. (a) A reported probability is held to calibration like any other number:
among the experiments where `prob_beat_control` is about 0.8, the challenger should truly be better
in about 80%. (b) Every conclusion text says only what its result's fields support: no winner,
direction, significance or probability wording beyond them, in every engine. This note measures
both, lists what has to change, and proposes the gate that keeps it so.

## 1. Goal

- **(a)** A calibration module for the Bayesian probabilities, with a reliability table for the A10
  page. Under the prior in use it is a gate. In worlds that prior does not describe, it is
  reference rows that show how far the probabilities can be off.
- **(b)** One rule set for conclusion texts (§5), every generator brought in line with it (§6),
  and a test that checks each generator's text against its fields (§7).

C1.7 changes no numbers. It changes conclusion texts (allowed in a minor release by
[stability](../../stability.md): "programs should read the fields and `risk_flags`, not the text")
and fixes one text that contradicts its fields (§6.4).

## 2. Why a posterior probability is calibrated under its prior

Let θ be drawn from the prior, y from the model given θ, and q(y) = P(A | y) the posterior
probability of an event A (for example p₁ > p₀). For any set B of values of q,

P(A, q(y) ∈ B) = E[1{q(y) ∈ B} · P(A | y)] = E[1{q(y) ∈ B} · q(y)],

so among the experiments whose reported q falls in B, the share where A is true equals the mean of
the reported q. This holds for every prior, every sample size and every split, but only when θ
really is drawn from the prior the engine uses. A reliability check under that prior therefore
tests the implementation (the posterior, the per-arm history split, the lift-prior weights,
`prob_being_best`), not the method. A check in another world tests how much the prior matters.

The engine's q is a Monte Carlo estimate. Its error (`prob_beat_control_mc_se`, about 0.002 at
the default 100,000 draws and below 0.004 when the lift prior leaves a fifth of the draws effective) is small next to a bin and does not shift a bin's mean.

## 3. Measurements (prototype)

Each experiment: draw the rates, draw binomial data, call `run_probability_analysis` with 20,000
draws, and record each challenger's `prob_beat_control` and whether it truly beats the control.
About 3 ms an experiment with two arms, 4 ms with three; 4,000 experiments a design.

### 3.1 Under the prior in use

The rates are drawn from the engine's own joint prior: the arms' Beta priors (with `history=`,
the split of `arm_priors`), times the lift prior on every challenger's log lift, by rejection.
History: 3,000 conversions in 100,000 visitors, weight 0.1.

| Design | Lift prior | Reports | Worst bin, in standard errors | ≥ 0.95: mean reported / true share |
|---|---|---|---|---|
| 2 arms, 20,000 each, history | narrow, centred at 0 | 4,000 | 1.6 | 0.981 / 0.983 (421 reports) |
| 2 arms, 5,000 each, history | medium, centred at 0 | 4,000 | 1.5 | 0.971 / 0.984 (124) |
| 3 arms, 20,000 each, history | narrow, centred at +5% | 8,000 | 2.1 | 0.985 / 0.983 (2,180) |
| 3 arms, 1,000 each, flat (100 experiments) | default N(0, 1) | 200 | 1.8 | 0.999 / 1.000 (102) |

Twelve bins a design; the standard error of a bin is √(Σ q(1 − q)) / m over its m reports. With
three arms `prob_being_best` averages 0.434 against a true share of 0.437. Under the flat Beta(1, 1)
the rates spread over (0, 1), so almost every experiment is decided and the check says little; it
stays in the grid as a check of the default path only.

### 3.2 In a world of small effects

Control rate from Beta(30, 970) (about 3%), each challenger's true log lift from N(0, τ). The
engine runs with the prior named in the table, which is much wider than τ.

| τ (true lifts) | Visitors an arm | Lift prior | Reports ≥ 0.95 | Their mean | True share |
|---|---|---|---|---|---|
| 0.02 (about ±2%) | 5,000 | default N(0, 1) | 200 | 0.975 | 0.655 |
| 0.02 | 50,000 | default | 318 | 0.978 | 0.874 |
| 0.05 (about ±5%) | 5,000 | default | 249 | 0.977 | 0.791 |
| 0.05 | 50,000 | default | 683 | 0.986 | 0.978 |
| 0.15 | 5,000 | default | 653 | 0.984 | 0.962 |
| 0.15 | 50,000 | default | 1,404 | 0.995 | 0.996 |
| 0.02 | 50,000 | narrow N(0, 0.1) | 262 | 0.977 | 0.893 |
| 0.05 | 50,000 | narrow | 620 | 0.985 | 0.982 |

The standard error of a true share is about 0.03 at 200 reports. The low bins are off the other
way: at τ = 0.02 and 5,000 visitors, reports below 0.05 are wrong 41% of the time. When true
effects are small next to the noise, the posterior under a wide prior follows the data, and the
data overstate the effect (the winner's curse). "Strong Winner … You can confidently roll this
out" is then wrong one time in three. The narrow prior (σ 0.10) is still five times τ = 0.02
and helps little. Only a prior as narrow as the real spread of effects repairs this, and that
spread is a property of the user's experiments, not of the method.

So the texts cannot claim more than "under the priors used" (§6.1), the A10 page shows both
tables, and the remedy, a lift prior estimated from past experiments, is a separate item
(§9, decision 4).

## 4. The reliability module

`tests/calibration/test_bayesian_reliability.py`, in the suite of the
[calibration gate](calibration-gate.md) (marker, seeds from cell ids plus `FOE_CALIBRATION_SEED`,
JSON report for A10).

- **Gate cells (claim "exactly", per bin):** |true share − mean reported| ≤ 4 standard errors of
  §3.1, in every bin with at least 30 reports, for `prob_beat_control` and, with three arms,
  `prob_being_best`. Designs: the four of §3.1 (the flat one with 4,000 experiments), a flat
  design with 200 : 50 visitors, and 1 : 4 splits both ways (20,000 and 5,000 visitors) under
  history with the narrow prior, where the history split matters most: seven designs of 4,000
  experiments.
- **Reference rows:** the eight worlds of §3.2, reported per bin, not gated.
- **Cost:** about 3 ms an experiment, so roughly 2 minutes for gate and reference rows together,
  timed on one design before the full run. The designs can run in parallel processes
  (`FOE_CALIBRATION_WORKERS`, as in the continuous module) if needed.
- **Oracle:** a new R notebook, `19_bayesian_reliability.ipynb`, draws its own experiments from
  the same priors with R's generator and computes P(p₁ > p₀) by numerical integration over the
  two Beta posteriors (with the lift prior as a weight on the grid), with no Monte Carlo in the
  reported value. It checks the bins of two §3.1 designs and one §3.2 world against the engine's
  tables.

## 5. Rules for conclusion texts

A conclusion is a sentence about one result. It may say only what the result's fields say.

1. **No actions.** No "roll out", "discard", "safe", "recommended", "do not deploy", "the test
   should be stopped". What to do is a decision with costs the engine does not know. The
   machine-readable recommendation is A2, opt-in. A text may say what a test *allows* (an
   always-valid test can stop at a boundary with its error rate kept), not what the user should do.
2. **No absence-of-effect claims from a non-significant test.** Not "flat", "performs
   similarly", "likely due to random chance", "independent", "the split matches". A
   non-significant result says the data do not show a difference. Where the generator has the
   interval, it quotes it: these are the effects the data do not rule out.
3. **Direction and significance as in the fields.** "Better / worse / gain / loss" follow the sign
   of the field the text names. "Significant" appears only when the result's `is_significant` (or
   boundary crossing) is true. Strength words ("clear", "strong", "minimal", "heavily") are not
   used: the number is quoted instead.
4. **Numbers come from fields and cannot round to the impossible.** A probability estimated by
   Monte Carlo prints as "> 99.9%" or "< 0.1%", never "100.0%" or "0.0%". A p-value prints as
   "p < 0.001", never "p = 0.0000".
5. **State what a probability is conditional on.** A Bayesian probability says "under the priors
   used". With several challengers and no correction for multiplicity, the text says so.
6. **Name the scale.** An effect on a log-odds or log scale is not described as a "sum" or a
   difference in rates.

## 6. Audit

Every generator that writes a `conclusion`. The proposed wording is a sketch; the final text is
written in the implementing PR, and the tests of §7 decide.

### 6.1 Bayesian (`foe/bayesian/engine.py`)

| Text now | Problem | Proposed |
|---|---|---|
| "Strong Winner: … has a 97.4% probability of outperforming the control … You can confidently roll this out." | Rules 1, 3, 5. In a world of small effects true one time in three (§3.2); with three challengers one passes in about 11% of experiments with no difference | "Likely better (≥ 95%): '{v}' beats the control with probability 97.4% under the priors used, and is the best arm with probability …." With several challengers: "One of 3 challengers; no correction for multiplicity." |
| "Clear Loser: … only a 6.0% chance … It is recommended to discard this variant." | Rules 1, 3 | "Likely worse (≤ 10%): '{v}' beats the control with probability 6.0% under the priors used." |
| "Inconclusive: … Collect more data before making a shipping decision." | Rule 1 (mild) | "Inconclusive: … beats the control with probability 63.0% under the priors used." |
| Monetary "Strong Winner … minimal expected risk (…)" | Rule 3: "minimal" is not a field | Quote expected gain and expected loss; drop "minimal" |
| "Asymmetric Bet: … heavily outweighs the expected risk … Consider rolling out if you have a high risk tolerance." | Rules 1, 3. Fires in 21–32% of experiments with no difference | Remove the category: these results fall under "Inconclusive", whose text quotes the expected gain and the expected loss (so the ratio stays visible) |
| "100.0%" for 0.9996 | Rule 4 | "> 99.9%" |

The thresholds (0.95 and 0.10) and the rule rates of the calibration gate stay as they are; only
the words change. `calibration-gate.md` §10 and `risk-flags.md` name the rules by their new labels.

### 6.2 Frequentist (z-test, Boschloo, non-inferiority, mSPRT)

| Generator | Text now | Problem | Proposed |
|---|---|---|---|
| `generate_conclusion_statement` | "… is a clear winner with … You can confidently roll this out." / "… You can confidently discard this variant." | Rules 1, 3 | "Significant positive difference: '{v}' converts better than the control, {impact}." The interval is quoted when given |
| same | "Inconclusive / Flat: … We cannot confidently conclude …" | Rule 2 | "Inconclusive: no statistically significant difference from the control; the difference is between {lo} and {hi} ({conf} interval)" |
| same, with FPR | "… rolling this out is well supported." / "treat this as provisional and consider replication before a full rollout" / "confirm before discarding" | Rule 1 | Quote the false-positive risk and what it is conditional on; no action |
| Boschloo | "Inconclusive / Flat: …" | Rule 2 | As the z-test |
| `_generate_ni_conclusion` | "We are 95% confident … The worst-case scenario is a difference of −0.40%, allowing for a safe rollout." | Rule 1; a confidence bound is not a worst case | "Non-inferiority shown: the one-sided 95% lower bound of the difference, −0.40%, is above −{margin}." |
| same | "Inconclusive / Too Risky: We cannot confidently guarantee … which violates our safety threshold." | Rules 1, 3 | "Non-inferiority not shown: the lower bound, −1.20%, is below −{margin}; a loss larger than the margin is not ruled out." |
| `generate_sequential_conclusion` | "Winner Declared: … can be stopped early, and the variant can be confidently rolled out." / "Significant Loss: … should be stopped and the variant not rolled out." | Rule 1 | "Significant gain (loss): '{v}' crossed the upper boundary after {d} days with a positive (negative) observed difference; the test can stop here with its error rate kept." |

The mSPRT trajectory statuses (`winner`, `loser`, `significant_loss`, `continue`, `cap_reached`)
are field values, not text. `loser` marks the futility boundary, which is not a loss (the
futility text already says so). Renaming a value is a contract change, left to A4b, which turns
these DataFrames into models.

### 6.3 Continuous, behavioural, interaction, SRM

| Generator | Text now | Problem | Proposed |
|---|---|---|---|
| `generate_continuous_conclusion` | "Significant Variance Detected: …" | The test is a test of means; "variance" names the wrong thing | "Significant difference in mean {kpi} {unit}: …" |
| same | "… The metric performs similarly across all groups." / "Review the summary statistics to identify the winning group." | Rules 2, 3 | Drop the first; "the overall test does not say which groups differ" |
| same | "'{x}' has the highest mean …" | Fine; say "observed" | "'{x}' has the highest observed mean …" |
| `generate_behavioral_conclusion` | "Flat: … The observed lift of … is likely due to random chance." | Rule 2: a p-value is not the probability that chance produced the lift | "No significant difference in {kpi} (p = …); the observed lift is {lift}." |
| `generate_interaction_conclusion` | "Independent: … It is safe to run them concurrently." | Rules 1, 2 | "No significant interaction (p = …): the data do not show these variants changing each other's effect." |
| same | "Synergy Detected: … higher conversion rate than the sum of their individual effects. Highly recommended to deploy together." | Rules 1, 6: the model is a logistic regression, so the term is on the log-odds scale; and no p-value or coefficient is quoted | "Positive interaction (coefficient {b} on the log-odds scale, p = …): together these variants convert better than their separate effects predict." |
| same | "Clash/Cannibalization: … Do not deploy these variants to the same users." | Rules 1, 6 | As above, negative |
| same (main effect) | "… significantly alters conversion rates on its own." | Rule 6; "on its own" means with the other tests at their control | "… changes the conversion rate when the other tests show their control (coefficient {b}, p = …)." |
| `generate_srm_conclusion` | "PASS: No Sample Ratio Mismatch detected … The traffic split matches the expected design. It is safe to proceed with the analysis." | Rules 1, 2 | "No sample ratio mismatch detected (p = …): the observed split is consistent with the design." |
| same | "Do NOT trust the conversion metrics … until the tracking or routing bug is resolved." | The cause need not be a bug | "… until the cause of the mismatch is found." |

### 6.4 Monetary, pretest, forecasting

| Generator | Text now | Problem | Proposed |
|---|---|---|---|
| `foe/frequentist/monetary.py`, one-sided `LESS` | "'B' is projected to cost at most 91,500 … the point estimate (−366,000) … not the floor." | **Contradicts its fields.** The one-sided interval is (−∞, −91,500): the loss is *at least* 91,500, and the point estimate is a loss of 366,000. Reproduced with `estimate_monetary_impact(-0.004, (-inf, -0.001), 10000, 50.0)` | "… projected to cost at least 91,500 …; the point estimate (a loss of 366,000) is the best single guess, not the ceiling." A `fixed` fragment |
| same, two-sided, significant | No check that the range excludes zero | The continuous version guards this (its test and its interval can disagree at the boundary) | The same guard |
| `generate_power_conclusion` | "… Increase runtime or expected effect." | Rule 1 | Drop |
| `generate_forecast_conclusion` (pretest) | "Forecast indicates no significant expected volume …" / "… the median forecast with a 95% confidence interval." | "Significant" without a test; an interval mentioned but not quoted | "The forecast expects no volume …"; quote the interval or name the field that holds it |
| `ForecastingEngine._generate_conclusion` | "… projected to total 12,345 (80% interval)." | The parenthesis reads as an interval for the total, which the result does not have (summing per-period bounds is not one) | "… projected to total 12,345 (sum of the per-period forecasts; their 80% intervals are in `forecast_points`)." |

Pretest sample-size and MDE texts and the continuous monetary text follow the rules already.

## 7. The statement tests (part b)

`tests/test_conclusion_statements.py`, in the default run (seconds):

1. **Vocabulary.** For every generator, over a grid of inputs (both signs, significant or not,
   probabilities in every Bayesian band, both monetary alternatives), no text contains a phrase
   from a banned list: "confident", "safe", "clear winner", "recommend", "roll out", "rolled out",
   "discard", "deploy", "flat", "random chance", "similarly", "worst-case", "100.0%", "0.0%",
   "p=0.0000".
2. **Consistency.** For each text from the same grid: a direction word matches the sign of its
   field; "significant" appears only with a significant result; every percentage and amount in the
   text equals the field it names, as formatted; a Bayesian text says "under the priors used" and,
   with several challengers, names the multiplicity.
3. **End to end.** Each engine is run on a few fixed data sets (null and an effect, equal and
   unequal arms), and the result's `conclusion` is checked by 1 and 2 against that result's own
   fields, so a generator cannot be called with the wrong arguments without a test failing.

The 51 existing assertions on texts in the unit tests are updated to the new wording.

## 8. Compatibility and release

- Conclusion texts change in every engine: one `changed` fragment that lists the new labels
  ("Strong Winner" → "Likely better", "Asymmetric Bet" removed, …), so callers who matched on a
  label can switch to the fields. The monetary `LESS` text gets a `fixed` fragment.
- No field, type or `schema_version` changes. Release 3.4.0 with A4b, or a minor release of its
  own if A4b is far off.
- Docs: `risk-flags.md` (the Bayesian section gets the §3.2 table and the new labels),
  `calibration-gate.md` §10 (labels), the A10 page (the reliability tables), the derivation
  note [bayesian-priors](../derivations/bayesian-priors.md) (labels in its examples).

## 9. Decisions

1. **The reliability gate** (§4): cells under the prior in use, per bin within 4 standard errors,
   seven designs of 4,000 experiments; the small-effect worlds as reference rows; R notebook 19
   as the oracle.
2. **The rules of §5** apply to every generator, enforced by the tests of §7.
3. **Bayesian labels**: "Likely better (P ≥ 95%)", "Likely worse (P ≤ 10%)", "Inconclusive"; the
   thresholds stay; "Asymmetric Bet" removed; texts say "under the priors used" and name the
   multiplicity with several challengers.
4. **A new roadmap item for the prior**, C1.16 (after C1.7, not blocking A4b): a lift prior
   estimated from the user's past experiments, the only repair for §3.2. C1.7 itself only states
   the condition.
5. **Non-significant frequentist texts quote the interval**, so the generators take `ci_diff`
   and `alpha` as arguments.
6. **The monetary `LESS` text** is fixed as a bug (`fixed` fragment), and the two-sided text gets
   the zero guard of the continuous version.
7. **The mSPRT status value `loser`** stays until A4b, which renames it as part of the model.

## 10. Sources

§2 is the definition of conditional probability; no source is needed. The winner's curse in §3.2
is the same selection effect as the false-positive risk the frequentist texts already report.
