# the recommendation checks guardrails (rule_version "4")

With guardrails in `analyze()`, `recommend()` applies them to every challenger the primary does
not already hold back:

- a guardrail shown to have regressed turns the action into `do_not_ship`, or
  `stop_and_rollback` under a sequential or group-sequential method, with the guardrail's upper
  interval end as evidence;
- a `ship` with an inconclusive guardrail becomes `continue_collecting_data`, with the
  guardrail's lower interval end as evidence;
- a `ship` with every guardrail non-inferior stays a `ship`, and its rationale says so.

`Recommendation.rule_version` is now "4", and `EvidenceKind` gains `guardrail_ci_low` and
`guardrail_ci_high`. Without guardrails the recommendation is unchanged; code that compares
`rule_version` with "3" needs to accept "4".
