# Machine-readable recommendation (roadmap item A2)

Status: **accepted 2026-12-18**; decisions in §10. Nothing is implemented yet.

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
  variants: list[str]                 the challengers the action applies to (empty for
                                      investigate_data_quality and continue_collecting_data
                                      over all arms)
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
  value: float | str                  copied from the comparison, never recomputed
  threshold: float | None             what it was compared with (alpha per comparison,
                                      probability level, boundary)
  field: str                          path of the source field, e.g. "comparisons[1].p_value"
                                      or "comparisons[0].looks[4].llr"
```

The action is `ship` plus `variants` rather than the roadmap's `ship_<variant>`, so it stays a
closed enum in the JSON schema (§10, decision 1). `RecommendedAction` and `EvidenceKind` are str-enums
like `RiskFlag`; their codes follow the same stability rule (new codes in a minor release,
renamed or removed codes only in a major).

`always_valid_p_value` and `repeated_p_value` from the roadmap are not evidence kinds yet: neither
engine computes them. They are new numbers and need their own derivation note and oracle, roadmap item C1.17 (§10, decision 7).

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

New module `tests/calibration/test_recommendation.py` (marker `calibration`, own CI runner), on
cells of the existing C1.3 grids for each method:

- **No difference:** P(top-level `ship`) at most the family alpha (frequentist methods) or 5%
  (Bayesian, at the level of decision 6), within the usual 4 Monte Carlo SE.
- **Challenger worse:** P(`ship` for that challenger) at most alpha / 2.
- **No difference:** P(`harm_shown`) at most alpha / 2 in every method (this is
  P(`stop_and_rollback`) in the sequential methods).
- **Reference rows:** P(`ship`) when the challenger is better (power), and the mSPRT's rates when
  read at the first crossing versus at the last look, to show why §2 reads the first crossing.

The frequentist rows mostly re-check C1.3 through the new mapping (the sign rules of §4, the first
crossing, the GSD sign). The Bayesian rows are new. Expected runtime: a few minutes. The cells and
design are timed before the full sweep.

## 9. Code, tests, versions

- `foe/core/models/recommendation.py`: the three models and two enums, exported from
  `foe.core.models`, with schemas in the snapshot.
- `foe/analysis/recommend.py`: the rules of §4–§6, about 200 lines.
- Tests `tests/test_recommendation.py`: each row of the §4 table on a hand-built result, the
  precedence of §5, the gating flag, several winners, the mSPRT first crossing, JSON round trip,
  and `recommend()` on a result read back from JSON. Public API, schema snapshot and
  `docs/stability.md` updated; a user-facing section in the `analyze()` reference.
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
