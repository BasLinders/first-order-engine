# One primary analysis (roadmap item C1.1)

Status: **implemented 2026-12-18**; decisions in §9. Settled during implementation:

- **Each `Verdict` carries the primary's verdict** (`primary_verdict`) and its own `agrees`, so
  a reader sees both sides without reading the A2 rows. The primary's verdict is computed from
  its fields by the same rule as the check's. It equals A2's `ship` / `harm_shown`, except with
  a `look_id`, where A2 says `continue_collecting_data` whatever the data show.
- **A fourth verdict, `untestable`**, for a comparison with `insufficient_variance`. Such a
  challenger is not compared (`agrees` is true), as §6 says.
- **The frequentist verdict is strict** (p < 2τ), as `is_significant` is (p < alpha).
- **Where the models live.** `SensitivityCheck` is in `foe/core/models/analysis.py`, next to the
  `Comparison` union it uses; `Verdict` and `VerdictKind` are in `foe/core/models/sensitivity.py`.
  `AnalysisMethod` moved to `foe/core/models/methods.py` so that `AnalysisSettings` can type
  `sensitivity_methods` with it; it is still exported from the same packages.
- **A check runs with its own options and alternative**, on the call's counts, alpha (0.05 when
  the primary is Bayesian) and `look_id`.
- **The exact method has no calibration rows** (§7): one analysis takes about 2 seconds at 100
  visitors an arm, too slow for Monte Carlo rows.
- **Tests**: `tests/test_sensitivity.py`, 37 tests in about 8 s; calibration module
  `tests/calibration/test_methods_disagree.py`, 40 rows, about 1½ minutes on 8 workers.

## 1. Goal

Running several methods on one experiment and reporting the one that "worked" is a way to find
effects that are not there: every extra method is another chance at a false positive. C1.1 makes
the structure explicit:

- **One primary analysis.** The method the caller names (`analyze(method=...)`) is the primary.
  Its comparisons, `risk_flags` and `recommendation` (A2) are the result, whatever the other
  methods say.
- **Sensitivity checks.** Other methods run on the same data on request and are reported next to
  the primary, never in its place.
- **`methods_disagree`.** A diagnostic flag (A1 reserved the code) when a sensitivity check
  reaches a different conclusion from the primary for some challenger. It tells the reader the
  conclusion depends on the method, which usually means the data are near a threshold or the
  methods' assumptions matter here (small counts, unequal arms).

"Named before data is seen" cannot be checked from one call: FOE sees the method only when it is
asked to analyse. C1.1 echoes the primary and the sensitivity methods in `analysis_settings`;
C1.2 (the analysis plan) checks them against a plan written before the data and flags a change.

C1.1 computes no new statistic. The sensitivity methods are the existing engines, unchanged, so
it needs no derivation note. The flag is a decision rule and gets reference rows in the
calibration suite (§7).

## 2. Today

`analyze()` runs the SRM check and one method (A4b). A caller who wants a second opinion calls it
again with another `method` and compares the results by hand, with nothing to say which one is
the primary or whether they agree.

## 3. Which conclusions to compare

Each method concludes at its own level. The fixed and exact tests are two-sided at alpha per
comparison: a benefit needs p ≤ alpha with a higher rate, so each direction has alpha / 2. The
Bayesian rule (A2) is one-sided: benefit at P(beat control) ≥ 0.95 ** (1 / k). Comparing A2's
actions directly would compare a 2.5% tail with a 5% tail.

Prototype: one challenger, equal arms, the fixed test at alpha 0.05 against the Bayesian method
(default priors, 20,000 draws), 4,000 experiments a design. Share of experiments whose verdicts
(benefit / harm / none) differ:

| Design | True lift | At each method's own level | At matched levels (tail 2.5%) |
|---|---|---|---|
| 1% base rate, 2,000 an arm | 0 | 3.1% | 1.3% |
| | +10% | 3.9% | 1.0% |
| | +20% | 5.2% | 1.5% |
| 5% base rate, 5,000 an arm | 0 | 4.8% | 0.1% |
| | +10% | 9.3% | 0.5% |
| | +20% | 11.4% | 0.7% |

At their own levels the methods disagree in up to 11% of experiments, almost all from the level
mismatch: the flag would fire on a design choice, not on the data. At matched levels they
disagree in 0.1–1.5%, more at the small base rate, where the normal approximation and the prior
matter. So the flag compares verdicts at one level (decision 3):

- **The tail level τ** is the primary's one-sided error per comparison: alpha per comparison / 2
  for a two-sided fixed or exact test, alpha per comparison for a one-sided one, and
  1 − 0.95 ** (1 / k) for the Bayesian primary.
- **Verdict of a frequentist method** (fixed, exact): benefit when the higher rate has p ≤ 2τ
  (two-sided) or p ≤ τ (one-sided `greater`), harm likewise for the lower rate, none otherwise.
  The sensitivity method keeps its own `alternative`.
- **Verdict of the Bayesian method:** benefit when P(beat control) ≥ 1 − τ, harm when ≤ τ, none
  otherwise.

The primary's verdict at τ is exactly its A2 `ship` / `harm_shown`, so the flag never contradicts
the recommendation it sits next to. The sensitivity results themselves are reported at their own
settings (the comparisons as their engine returns them); only the verdicts are matched.

## 4. API

```text
analyze(..., method="fixed", sensitivity=["bayesian", ExactOptions(max_visitors_per_arm=500)])

AnalysisResult
  ...                                   the primary, unchanged
  sensitivity: list[SensitivityCheck]   empty unless asked for
  risk_flags                            + methods_disagree when a verdict differs

SensitivityCheck
  method: AnalysisMethod
  comparisons: list[Comparison]         as the engine returns them, one per challenger
  verdicts: list[Verdict]               one per challenger, at the primary's level τ
  agrees: bool                          every verdict equals the primary's
  analysis_settings: AnalysisSettings   the sensitivity method's own echo

Verdict
  variant: str
  verdict: benefit | harm | none | untestable   (VerdictKind)
  primary_verdict: VerdictKind          the primary's verdict at the same level
  agrees: bool                          verdict == primary_verdict, or either is untestable
  tail_level: float                     τ
  evidence: Evidence                    p_value or probability_beats_control, with its field
                                        path ("sensitivity[0].comparisons[1].p_value")
```

`sensitivity` takes method names or options models (the options model names its method, as
`options=` does for the primary). A method may appear once and not as the primary. The primary's
own verdicts are on each `Verdict` (`primary_verdict`), so `AnalysisResult` gains no field
for them. `analysis_settings` gains `sensitivity_methods` (the list, in order); the
primary is `method`.

`recommend()` reads only the primary. `methods_disagree` is a diagnostic flag, so under A2's
decision 8 it appears in `caveats` and does not change the action.

## 5. Which methods can be sensitivity checks

| Primary | Sensitivity checks allowed |
|---|---|
| `fixed`, `exact`, `bayesian` | the other two |
| `sequential`, `group_sequential` | none (decision 2) |

A fixed-horizon method run on a sequential experiment answers a different question (it ignores
the looks; on an interim look it is invalid), and the two sequential methods need different
plans (τ against a planned maximum). Mixing them would make the flag fire on design differences.
C1.2 can revisit this when a plan states both.

The exact method takes 2 s at 100 visitors an arm, 9 s at 400 and 45 s at 1,000, and refuses
more than `max_visitors_per_arm` (default 1,000) as it does as a primary (decision 4).

## 6. Flags and the SRM gate

- The SRM check is not a sensitivity check: it runs on every `analyze()` call, with or without
  `sensitivity`, once, before the primary (A4b). Its gating flag applies as today and gates the
  whole result, the sensitivity checks included.
- A sensitivity check's own flags (for example `sparse_conversions` from the exact test) stay on
  its comparisons and are not merged into the result's `risk_flags`: they describe a method the
  caller did not choose. `methods_disagree` is the only flag C1.1 adds to the result.
- A challenger with `insufficient_variance` in the primary or in a sensitivity check is left out
  of the comparison (verdict none on both sides is not agreement on anything).

## 7. Calibration

The primary's numbers cannot change: a unit test checks that every comparison, flag and the
recommendation are identical with and without `sensitivity` (apart from `methods_disagree` and
`analysis_settings.sensitivity_methods`).

Reference rows in the calibration module `tests/calibration/test_methods_disagree.py`: the rate
of `methods_disagree` for the fixed primary with a Bayesian check and the Bayesian primary with a
fixed check, each replicate through `analyze` end to end. Designs: base rates 1% and 5%, 5,000
control visitors, equal arms and 4:1, one and three challengers; the first challenger moved by
−20%, −10%, 0, +10% and +20%; 1,000 replicates. They are reference rows, not claims: there is no
nominal rate for disagreement. The exact method has none: at about 2 seconds an analysis even at
100 visitors an arm, a Monte Carlo row is out of reach.

Results (share of experiments with `methods_disagree`, range over the five lifts):

| Design | Fixed primary, Bayesian check | Bayesian primary, fixed check |
|---|---|---|
| 1%, equal arms, 1 challenger | 0.3–0.8% | 0.6–1.2% |
| 1%, equal arms, 3 challengers | 0.4–1.6% | 1.1–1.8% |
| 1%, 4:1, 1 challenger | 0.5–4.3% | 1.1–5.0% |
| 1%, 4:1, 3 challengers | 1.1–3.1% | 2.0–5.3% |
| 5%, equal arms, 1 challenger | 0.3–0.5% | 0.1–1.2% |
| 5%, equal arms, 3 challengers | 0.6–0.9% | 0.5–1.7% |
| 5%, 4:1, 1 challenger | 0.5–2.5% | 0.9–2.1% |
| 5%, 4:1, 3 challengers | 0.5–2.1% | 1.1–2.5% |

With equal arms the methods disagree in at most 1.8% of experiments. With unequal arms, more at
the 1% base rate and most when the challenger is worse (−20%), up to 5.3%: there the normal
approximation of the fixed test and the Beta prior shared by arms of different size (C1.15)
weigh the data differently. The flag fires where the conclusion really depends on the method.

## 8. Code, tests, versions

- `foe/core/models/sensitivity.py`: `Verdict`, `VerdictKind`; `SensitivityCheck` in
  `analysis.py`; exported, with schemas.
- `foe/analysis/sensitivity.py`: τ, the verdicts, the comparison; `facade.py` runs the
  sensitivity methods after the primary.
- `RiskFlag.METHODS_DISAGREE` (diagnostic), `docs/risk-flags.md`.
- Tests `tests/test_sensitivity.py`: τ for each primary, verdicts on hand-edited results, the
  primary unchanged, a real disagreement, refused combinations, JSON round trip and evidence
  paths.
- Release: additive, 3.5.0 with A2. Fragment `sensitivity-checks.added.md`.

## 9. Decisions

Each decision states what was chosen and why; the alternative follows.

1. **API.** `analyze(sensitivity=[...])` with method names or options models, results in
   `AnalysisResult.sensitivity`: the checks need the counts, the looks and the options, which
   `analyze()` has and a stored result does not. Alternative: a separate
   `sensitivity(result, methods)` function that re-runs on a result's counts.
2. **Sequential primaries get no sensitivity checks** in C1.1 (§5): a fixed-horizon method on a
   sequential experiment answers a different question, and the two sequential methods need
   different plans. Alternative: allow the other sequential method, with its options required.
3. **Verdicts are compared at the primary's tail level τ** (§3), so the flag fires on the data
   (0.1–1.5% in the prototype), not on the methods' different levels (3–11%), and the primary's
   verdict equals its A2 recommendation. Alternative: compare A2's actions at each method's own
   level.
4. **The exact method as a check** runs under its usual cap and raises above it, as it does as
   a primary. Alternative: skip it above the cap and record the skip in the result.
5. **Sensitivity methods are opt-in**, with no default checks: a second method in every result
   costs time (the exact method especially) and invites reading the check instead of the
   primary. The SRM check is not affected: it is a data-quality gate, not a sensitivity check,
   and keeps running on every call (§6). Alternative: a default set per primary (for example
   the Bayesian method for a fixed primary).
6. **A sensitivity check's own flags stay on its comparisons** (§6): they describe a method the
   caller did not choose, and in `risk_flags` they would reach A2's `caveats`. Alternative:
   merge them into the result's `risk_flags`.
7. **Echo only.** `analysis_settings` records the primary and the sensitivity methods; checking
   them against a plan made before the data is C1.2. Alternative: wait for C1.2 and do both
   together.
