# group-sequential: no relative effect when the control's mean is not positive

A group-sequential result for a mean, read by `analyze()` as a secondary metric or a guardrail on the
relative scale, no longer uses its relative interval when the control's mean is zero or negative (more
refunds than sales): a relative lift has no direction there. A relative guardrail is refused; use
`scale="difference"`. The sequential engines' own results do not change.
