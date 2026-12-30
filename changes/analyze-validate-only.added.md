# check a call to `analyze()` without its outcome

`analyze(..., validate_only=True)` takes the same arguments and returns an `AnalysisValidation`: the
sample ratio check, the check against the plan, the settings with their `input_hash`, the flags on the
data, the design and the plan, and `passed`, which is false when a flag gates the result. It has no
rate, effect, p-value or interval. It raises exactly when the analysis would, so a call that passes
can be repeated without `validate_only`. The analysis runs inside it, so it takes as long.
