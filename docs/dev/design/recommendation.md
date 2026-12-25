# Machine-readable recommendation (roadmap item A2)

Status: **implemented 2026-12-18**; decisions in §10. Settled during implementation:

- **`Evidence` has `value: float | None` and a separate `status: str | None`**, not one
  `float | str` field: JSON writes non-finite floats as the strings "Infinity" and "NaN"
  ([stability](../../stability.md#json-encoding)), which a `float | str` union would read back as
  text. A boundary of `inf` (a GSD look before alpha is spent) round-trips as a number.
- **`variants` lists the challengers with the overall action for every action** except
  `investigate_data_quality`, where it is empty.
- **Direction for the fixed and exact tests** comes from the arms' observed rates
  (`arms[i].rate - arms[0].rate`), so it is defined when `uplift` is not (control rate 0).
- **The overall `ship` orders `variants` by observed rate**, highest first; the rationale says
  that this is not a ranking.
- **Calibration claims for the Bayesian rules** are 5% for all three gated rows (§8): its ship
  and harm rules are each one-sided at the family level 0.95, so P(`harm_shown`) under no
  difference is about 5% by construction, not alpha / 2.
- **The exact method has no calibration cells.** It shares the fixed method's rule code, C1.3
  gates its test's rates, and one analysis takes about 7 seconds (n = 400).
- **Calibration** (`tests/calibration/test_recommendation.py`, 128 cells, about 2¾ minutes on 8
  workers and 3¾ on 4): every gated cell passes; results in §8. With three challengers the
  worse and the better challenger share one run (§8), which cut the work by about a fifth
  without changing any claim's replicates. Since 2026-12-19 the cells are split over two
  modules with shared code in `_recommendation.py`, each on its own CI runner:
  `test_recommendation.py` (fixed, Bayesian; 96 tests, about 2 minutes on 4 workers) and
  `test_recommendation_sequential.py` (mixture sequential, group-sequential; 32 tests, about
  2½ minutes on 4 workers). Cell ids and seeds are unchanged, and the report is identical.
  Since 2026-12-23 the sequential module is split again, after C1.17 made each sequential
  analysis 5 to 15 times slower (the always-valid interval and the repeated p-value at every
  look): `test_recommendation_sequential.py` (mixture sequential; 16 tests) and
  `test_recommendation_group_sequential.py` (group-sequential; 16 tests), each on its own CI
  runner. The report is again identical.
- **Unit tests are in `tests/test_recommend.py`**: pytest cannot collect two test modules with
  the same name, and the calibration module is `test_recommendation.py`.
- **Unit tests** `tests/test_recommend.py`: 39 tests in about 9 s.

## 1. Goal

`AnalysisResult` has every number a decision needs, but the decision itself exists only as prose
(`conclusion`, the trajectories' `status`). An automated caller has to re-implement FOE's decision
rules, and it can get them wrong (for example, by reading a two-sided GSD `significant` as a win).
A2 adds an optional `recommendation` to `AnalysisResult`: one action from a closed set, the
challengers it applies to, and the evidence behind it, each piece pointing at a field of the
result.

A2 is a **decision rule on top of existing numbers**. It computes no new statistic: every value in
its evidence is copied from a comparison. So it needs no derivation note. Like any decision rule,
it is held to calibration (rule 5): the rate at which it says `ship` when nothing works, or when
the challenger is worse, is measured and gated (§8).

It is **opt-in** (`None` by default) because an action is a stronger claim than a p-value: the
caller asks for it.

Out of scope, and left room for: guardrails and metric roles (B3; a regressed guardrail will
block `ship`), the region of practical equivalence (B4; it will separate "no effect detected" from
"equivalent"), state across looks (A6), the analysis plan (C1.2), and the causal gates of Part C.

## 2. Today

What each method of `analyze()` decides, per challenger:

| Method | Decision fields | Across challengers |
|---|---|---|
| `fixed` (score test) | `is_significant`, `p_value`, sign of `uplift`, `ci_diff`, `ci_relative` | Šidák-adjusted alpha |
| `exact` (Boschloo) | as `fixed`, plus `absolute_diff` | Šidák-adjusted alpha |
| `bayesian` | `prob_beat_control`, `prob_being_best`; bands at 0.95 and 0.10 | none |
| `sequential` (mSPRT) | each look's `status`: `winner`, `significant_loss`, `loser` (futility), `continue`, `cap_reached` | Bonferroni on the boundary |
| `group_sequential` | each look's `status`: `significant`, `continue`, `cap_reached`; sign from `z_score` | Šidák-adjusted alpha |

Four things need care:

- **Direction.** A two-sided GSD `significant` says nothing about direction. The recommendation
  takes it from the sign of `z_score`.
- **The mSPRT status is computed per look and is not sticky.** The LLR can cross the upper
  boundary and fall back below it later, so the last look can read `continue` after a crossing.
  The mSPRT's error guarantee holds at the *first* crossing, so the recommendation reads the
  first look whose status is `winner` or `significant_loss`, not the last look. The GSD status
  already stays `significant` once reached.
- **The Bayesian bands have no correction across challengers.** With three challengers and no true
  difference, some challenger is "Likely better" in 13% of experiments (measured in §6).
- **The fixed and exact tests are valid only at the planned sample size.** FOE does not know the
  plan (C1.2). A `look_id` signals repeated looks and adds `fixed_horizon_peeking`.

The metric is a conversion rate, and a higher rate is better. Metric direction arrives with B3.

## 3. The model

```text
Recommendation
  action: RecommendedAction           ship | continue_collecting_data | do_not_ship
                                      | stop_and_rollback | investigate_data_quality
                                      (stop_and_rollback from the sequential methods only)
  variants: list[str]                 the challengers with this action (empty for
                                      investigate_data_quality); for ship by observed rate,
                                      highest first
  rationale: str                      one or two sentences, generated from the fields below
  by_variant: list[VariantRecommendation]   one per challenger, in arm order
  blocking_flags: RiskFlags           gating flags that forced investigate_data_quality
  caveats: RiskFlags                  diagnostic flags of the result, carried for the reader
  rule_version: str                   "1"; bumped whenever a rule in §4–§6 changes

VariantRecommendation
  variant: str
  action: RecommendedAction           as above, never investigate_data_quality
  harm_shown: bool                    the comparison shows the challenger's rate below the
                                      control's, whatever the action; the caller decides
                                      what to do about it (§4)
  evidence: list[Evidence]

Evidence
  kind: EvidenceKind                  p_value | probability_beats_control | relative_ci_low
                                      | diff_ci_low | diff_ci_high | llr | z_score | status
                                      | always_valid_p_value | repeated_p_value
  value: float | None                 copied from the comparison, never recomputed;
                                      None for kind status
  status: str | None                  the look's status, for kind status
  threshold: float | None             what it was compared with (alpha per comparison,
                                      probability level, boundary)
  field: str                          path of the source field, e.g. "comparisons[1].p_value"
                                      or "comparisons[0].looks[4].llr"
```

The action is `ship` plus `variants` rather than the roadmap's `ship_<variant>`, so it stays a
closed enum in the JSON schema (§10, decision 1). `RecommendedAction` and `EvidenceKind` are str-enums
like `RiskFlag`; their codes follow the same stability rule (new codes in a minor release,
renamed or removed codes only in a major).

`always_valid_p_value` and `repeated_p_value` joined `EvidenceKind` with roadmap item C1.17 (§10,
decision 7; [derivation note](../derivations/sequential-p-values.md)). The mSPRT's evidence then
also carries the look's always-valid interval (`diff_ci_low`, `diff_ci_high`), and the
group-sequential test's its repeated interval (`diff_ci_low`, `diff_ci_high`, `relative_ci_low`).
Both p-values are unadjusted and compared with `alpha_per_comparison`. The actions are unchanged:
they still follow the LLR or z against the boundary, with which the p-values and intervals agree.
A result that predates these fields keeps its old evidence.

## 4. Rules per challenger

Each challenger first gets its own action from its comparison. "Harm" means evidence that the
challenger's rate is lower than the control's; "benefit" the reverse.

| Method | `ship` | `stop_and_rollback` | `do_not_ship` | `continue_collecting_data` |
|---|---|---|---|---|
| `fixed`, `exact` | significant, uplift > 0 | never | not significant, or significant with uplift < 0 | with a `look_id` (decision 3) |
| `bayesian` | P(beat) ≥ level (§6) | never | P(beat) ≤ 0.10 | otherwise |
| `sequential` | first crossing is `winner` | first crossing is `significant_loss` | `loser` (futility) or `cap_reached`, no crossing | `continue`, no crossing |
| `group_sequential` | `significant`, `z_score` > 0 | `significant`, `z_score` < 0 | `cap_reached` | `continue` |

One-sided tests: with `alternative="greater"`, a non-significant result is `do_not_ship` and
`harm_shown` is false, since the test cannot show harm. With `"less"`, every result is
`do_not_ship` on a fixed or exact test (`stop_and_rollback` on a group-sequential one when it
crosses), and `harm_shown` is true when it is significant.

`do_not_ship` means "no benefit shown at this sample". It does not claim that the challenger has
no effect, and its rationale says so. B4 later separates the two.

**Harm** (decision 4). Only the sequential methods say `stop_and_rollback`: they run while the
challenger is exposed, and a boundary crossing for harm is their stopping rule. The fixed, exact
and Bayesian methods analyse a test at its end and say `do_not_ship` for harm. Every method sets
`harm_shown` and keeps the evidence, so the caller can tell "no benefit shown" from "harm shown";
whether to roll anything back is the caller's decision.

With a `look_id` the fixed and exact tests give every challenger `continue_collecting_data`, and
the rationale points to the sequential methods (decision 3). A caller omits `look_id` at the
planned final analysis.

## 5. Combining challengers, and flags

**Gating flags come first.** If `risk_flags` holds any gating flag (today only `srm_detected`), the
action is `investigate_data_quality`, `blocking_flags` lists the flags, `by_variant` still carries
each challenger's own action for the record, and `variants` is empty. When Part C adds causal
gating flags, each one maps here too.

**`insufficient_variance`** on a challenger (no conversions, or no variance) makes its action
`continue_collecting_data`: the test said nothing.

**The top-level action** otherwise, by precedence:

1. `ship` if any challenger is `ship`; `variants` lists every winner, ordered by its estimate
   (decision 5).
2. `stop_and_rollback` if any challenger is `stop_and_rollback` (sequential methods only);
   `variants` lists them.
3. `continue_collecting_data` if any challenger is still `continue_collecting_data`.
4. `do_not_ship` otherwise.

A winner and a harmful challenger in the same experiment give `ship` at the top and
`harm_shown` (with `stop_and_rollback` on the sequential methods) in the harmful challenger's
`by_variant` entry; the rationale names both.

**Several winners.** No method in `analyze()` tests one challenger against another, so FOE cannot
say which of two winners is better. The action is still `ship`, and `variants` lists every winner,
ordered by point estimate for convenience, not as a claim; the rationale says that they were not
compared with each other (decision 5). Whether to run the test longer to separate them is the
caller's decision.

**Guardrails** (B3, `rule_version` "4"; [derivation note](../derivations/metric-roles-rope.md),
§5.4 and decision 7). With guardrails in `analyze()`, each challenger's action from §4 then passes
through its guardrails, unless it is already held (a `look_id` on a fixed or exact test, or a stop
before the plan):

- a guardrail `regressed` for that challenger gives `do_not_ship`, or `stop_and_rollback` under a
  sequential or group-sequential method, with the guardrail's upper interval end as evidence
  (`guardrail_ci_high`, threshold −margin);
- a `ship` with a guardrail `inconclusive` becomes `continue_collecting_data`, with the lower
  interval end as evidence (`guardrail_ci_low`); `guardrail_inconclusive` is then acted on and not
  listed again among the diagnostic flags;
- a `ship` with every guardrail `non_inferior` stays `ship`, and the rationale says so.

The chance of shipping while a guardrail is worse by its margin is at most the guardrail's level
(`tests/calibration/test_metric_role_rates.py`: 2.5% at 2.5%).

**Region of practical equivalence** (B4, also `rule_version` "4"; [derivation
note](../derivations/metric-roles-rope.md), §6.3 and decision 11). With a ROPE in `analyze()`, each
challenger's action passes through its ROPE status before the guardrails, unless it is already
held as above or has `insufficient_variance`:

- a `ship` whose interval lies `inside` the ROPE becomes `do_not_ship`: significant but too small
  to matter;
- an action neither `ship` nor harmful (`do_not_ship`, `continue_collecting_data`) whose interval
  lies `inside` the ROPE becomes `do_not_ship`: practically equivalent to the control. Under the
  sequential methods this stops a test for equivalence, which their intervals allow at any look;
- every other status, and a harmful challenger, keeps its action; the rationale names the status.

The evidence adds `rope_status` and the interval's ends (`rope_ci_low`, `rope_ci_high`) with the
limit each was compared with. When every `do_not_ship` challenger is `inside`, the lead sentence
says the effect is within the region of practical equivalence instead of "no benefit was shown".

**Diagnostic flags do not change the action** (decision 8). They are copied into `caveats` and named in
the rationale. Turning, say, `high_false_positive_risk` into a different action would need its own
calibration as a decision rule.

## 6. The Bayesian level across challengers

The bands at 0.95 and 0.10 hold their nominal rates with one challenger only. Prototype: rates
drawn equal (5% conversion, 10,000 visitors an arm, default priors, 20,000 draws), 4,000
experiments per design, share of experiments in which *some* challenger meets each candidate ship
rule (Monte Carlo SE about 0.35 percentage points at 5%):

| Rule for `ship` | 1 challenger | 3 challengers |
|---|---|---|
| P(beat control) ≥ 0.95 (today's "Likely better" band) | 5.25% | 13.0% |
| P(beat control) ≥ 0.95^(1/k), k challengers (0.983 at k = 3) | 5.25% | 4.9% |
| P(beat control) ≥ 0.95 and P(being best) ≥ 0.95 | 5.25% | 0.8% |

The second rule keeps the family's rate near 5% at no cost when k = 1. The third is far below 5%
and so has less power. A2 uses the second (§10, decision 6), with the level in the evidence's
`threshold`; `harm_shown` mirrors it (P(beat) ≤ 1 − 0.95^(1/k)), while the action for harm is
`do_not_ship` (decision 4). These numbers come from one
design; the calibration module (§8) measures the chosen rule over the C1.3 Bayesian grid,
including the unequal-arm cells where the shared prior favours the smaller arm (C1.15).

This rule is calibrated in the frequentist sense: it bounds how often `ship` is wrong when nothing
works. It does not change any reported probability or the conclusion texts' bands.

## 7. API

- `foe.analysis.recommend(result: AnalysisResult) -> Recommendation`: a pure function of the
  result. It reads only fields of the result, so a caller can apply it to a stored result,
  including one read back from JSON.
- `analyze(..., recommend: bool = False)`: when true, fills `result.recommendation` with
  `recommend(result)`. The default stays `None`, so a result is unchanged unless asked.
- `AnalysisResult.recommendation: Optional[Recommendation]`, replacing today's
  `recommendation: None`.

The rationale is generated from the evidence and checked like the conclusion texts (rule 13, C1.7
§5): it claims nothing the fields do not support.

## 8. Calibration gate

Modules `tests/calibration/test_recommendation.py` (fixed, Bayesian),
`test_recommendation_sequential.py` (mixture sequential) and
`test_recommendation_group_sequential.py` (group-sequential), shared code in
`_recommendation.py` (marker `calibration`, one CI runner each). Every
replicate runs `analyze(..., recommend=True)` end to end on binomial counts, so the SRM gate, the
correction across challengers and the sign rules are all in the loop. Claims, at the usual 4
Monte Carlo SE:

- **No difference:** P(overall `ship`) at most alpha = 0.05 (Bayesian: 5%).
- **No difference:** P(some challenger has `harm_shown`) at most alpha / 2 for the frequentist and
  sequential methods (in the sequential methods this is P(`stop_and_rollback`)); at most 5% for
  the Bayesian method.
- **A challenger worse:** P(`ship` includes it) at most alpha / 2 (Bayesian: 5%).
- **Reference rows:** P(`ship` includes a better challenger), and for the mSPRT the same rate
  read at the last look instead of the first crossing.

With one challenger it is moved down in one run and up in another. With three, one run moves the
first down and the second up and leaves the third equal: a challenger's own action depends only
on its comparison with the control and on k, so each gets the distribution of a separate run,
with the same replicates.

Designs: fixed, base rates 1% and 5%, 1,000 and 20,000 control visitors, equal arms and 4:1, one
and three challengers, effect ±10% relative, 4,000 replicates; Bayesian, the same rates and
splits at 5,000 visitors, 20,000 draws, 2,000 replicates; mSPRT and GSD, 5%, 200 and 2,000
visitors an arm a day, 14 daily looks, one and three challengers, effect ±MDE (30% relative),
2,000 replicates.

Results (range over the designs):

| Claim | fixed | Bayesian | mSPRT | GSD |
|---|---|---|---|---|
| ship, no difference (≤ 5%) | 2.0–3.1% | 2.9–6.3% | 0.2–0.6% | 1.6–2.5% |
| harm shown, no difference (≤ 2.5%; Bayesian ≤ 5%) | 0.4–2.6% | 2.4–5.2% | 0.2–0.6% | 1.8–2.7% |
| ship when worse (≤ 2.5%; Bayesian ≤ 5%) | 0–1.4% | 0–1.9% | 0% | 0% |
| ship when better (reference) | 1.1–61.2% | 3.8–29.4% | 19.1–100% | 48.3–100% |

The Bayesian 6.3% is the 1% base rate with a 4:1 split and one challenger, the shared Beta
prior's known effect (C1.15, exactly 5.25%), within the band (up to 6.95% at 2,000 replicates). The frequentist ship rates sit near
alpha / 2: a two-sided test ships only in one tail. Read at the last look instead of the first
crossing, the mSPRT ships a better challenger less often (at 200 visitors a day: 24.9% against
31.1% with one challenger, 14.9% against 19.1% with three): a crossing can fall back.

## 9. Code, tests, versions

- `foe/core/models/recommendation.py`: the three models and two enums, exported from
  `foe.core.models`, with schemas in the snapshot.
- `foe/analysis/recommend.py`: the rules of §4–§6, `recommend()` and `bayes_level()`.
- Tests `tests/test_recommend.py`: each row of the §4 table on a real or hand-edited result,
  the precedence of §5, the gating flag, several winners, the mSPRT first crossing, JSON round
  trip, and `recommend()` on a result read back from JSON; every evidence value is checked
  against the field it names. Public API, schema snapshot and `docs/stability.md` updated (the
  action codes and evidence kinds are public like risk-flag codes; `rationale` is text). The
  `foe.analysis` reference page documents the new names from their docstrings.
- Release: additive, 3.5.0. `schema_version` stays "1": the field existed and was always `null`;
  it now holds an object when asked for.
- Fragment `recommendation.added.md`.

## 10. Decisions

Each decision states what was chosen and why; the alternative follows.

1. **Shape of the action.** `action: ship` with `variants: ["B"]`, so `RecommendedAction` is a
   closed enum in the schema and every code is listed in it. Alternative: `ship_<variant>` strings
   as in the roadmap, which leave the action an open string.
2. **How to opt in.** A pure `recommend(result)`, which also works on a stored result, plus
   `analyze(recommend=True)` for the common case. Alternative: only the flag, or only the function.
3. **Fixed and exact tests with a `look_id`.** Every challenger gets `continue_collecting_data`,
   and the rationale points to the sequential methods: a `look_id` means repeated looks
   (`fixed_horizon_peeking`), where neither a significant nor a non-significant fixed-horizon
   result is valid. A caller omits `look_id` at the planned final analysis. Alternative: apply the
   §4 rules and list the flag in `caveats`.
4. **Harm.** `do_not_ship` for harm in the fixed, exact and Bayesian methods; `stop_and_rollback`
   only in the sequential methods, whose boundary crossing for harm is a stopping rule. Whether to
   roll back is the caller's decision; `harm_shown` and the evidence give it what it needs.
   Alternative: `stop_and_rollback` for harm in every method.
5. **Several winners.** `ship` with every winner in `variants`, ordered by estimate, the rationale
   stating they were not compared with each other; running the test longer to separate them is the
   caller's decision. Alternative: `ship` only when exactly one challenger wins, and
   `continue_collecting_data` otherwise.

6. **Bayesian level.** `ship` when P(beat control) ≥ 0.95^(1/k) for k challengers, `do_not_ship` at
   ≤ 0.10, `harm_shown` at ≤ 1 − 0.95^(1/k), `continue_collecting_data` otherwise. It keeps the
   rate of a wrong `ship` near 5% with several challengers (4.9% with three, §6) and equals today's
   0.95 band with one. The reported probabilities and the conclusion texts' bands are unchanged.
   Alternatives: today's 0.95 band (13.0% with three challengers), or adding P(being best) ≥ 0.95
   (0.8%, less power).
7. **Evidence kinds.** Only kinds whose values exist today (§3). The always-valid p-value of the
   mixture sequential test and the repeated p-value of the group-sequential test are new numbers:
   they become roadmap item C1.17, with their own derivation note and oracle, and join
   `EvidenceKind` when it is done. Alternative: compute them in A2.
8. **Diagnostic flags.** Carried as `caveats`, never changing the action, except
   `insufficient_variance` (§5): what a diagnostic flag means for the decision is the caller's
   call, and a flag that changed the action would need its own calibration as a decision rule.
   Alternative: let chosen flags (for example `high_false_positive_risk`, `sparse_conversions`)
   downgrade `ship` to `continue_collecting_data`.
9. **Precedence of §5:** gating flags, ship, stop and roll back, continue, do not ship. A harmful
   challenger does not block shipping a winner; its `harm_shown` and the rationale tell the caller.
   Alternative: a challenger with `harm_shown` before ship, so one harmful challenger blocks
   shipping another.
