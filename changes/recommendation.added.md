# a machine-readable recommendation from `analyze()`

`analyze(..., recommend=True)` fills `AnalysisResult.recommendation`, and
`foe.analysis.recommend(result)` computes the same from any `AnalysisResult`, also one read back
from JSON. Without either, `recommendation` stays `None`, as before.

A `Recommendation` holds:

- `action`, one of `ship`, `continue_collecting_data`, `do_not_ship`, `stop_and_rollback` and
  `investigate_data_quality` (`RecommendedAction`), and `variants`, the challengers it applies to.
  With several winners, `ship` lists all of them, highest observed rate first. This order is not a
  ranking, because the challengers are not compared with each other.
- `by_variant`: one `VariantRecommendation` per challenger, with its own `action`, `harm_shown`
  (the comparison shows a lower rate than the control's) and `evidence`. Each `Evidence` copies a
  value from the result (`p_value`, `probability_beats_control`, an interval limit, the LLR, the
  z-score or a look's status), says what it was compared with (`threshold`) and names its source
  `field`, for example `comparisons[0].looks[4].llr`.
- `blocking_flags`, `caveats` (the diagnostic flags, which do not change the action),
  `rationale` (text for people) and `rule_version` ("1").

The rules:

- **Any gating flag** (`srm_detected`) gives `investigate_data_quality`.
- **`fixed` and `exact`:** a significant higher rate gives `ship`; anything else gives
  `do_not_ship`. With a `look_id` (repeated looks), every challenger gets
  `continue_collecting_data`, because a fixed-horizon test is valid only once, at the planned
  sample.
- **`bayesian`:** `ship` when P(beat control) is at least 0.95^(1/k) for k challengers, and
  `do_not_ship` at 0.10 or below. With three challengers, a 0.95 cut-off would ship in 13% of
  experiments without a difference; the split level keeps this near 5%.
- **The two sequential methods:** `ship` or `stop_and_rollback` at the first boundary crossing,
  with the direction from the data, and `do_not_ship` at futility or the cap. Only these methods
  say `stop_and_rollback`. Elsewhere harm is `do_not_ship` with `harm_shown`, and whether to roll
  back is your decision.

The overall action is the first of `ship`, `stop_and_rollback`, `continue_collecting_data` and
`do_not_ship` that any challenger has.

The action codes and evidence kinds follow the same stability rules as risk-flag codes;
`rationale` is text and may be reworded in a minor release. The new public names are
`Recommendation`, `RecommendedAction`, `VariantRecommendation`, `Evidence`, `EvidenceKind` (in
`foe.analysis` and `foe.core.models`) and `foe.analysis.recommend`.
