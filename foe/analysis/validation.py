"""
``analyze(validate_only=True)`` (roadmap item A7): the analysis runs, and only what does not depend
on its outcome is reported. Running it is what makes the check complete: some input is refused only
by the method's engine, a guardrail or the ROPE, and a list of checks kept next to them would drift.
"""

from foe.core.models import AnalysisResult, AnalysisValidation
from foe.core.models.validation import VALIDATION_FLAGS


def withheld(result: AnalysisResult) -> AnalysisValidation:
    """``result`` without its outcomes."""
    flags = [f for f in result.risk_flags if f in VALIDATION_FLAGS]
    return AnalysisValidation(
        method=result.method,
        metric_kind=result.metric_kind,
        variants=[arm.label for arm in result.arms],
        visitors=[arm.visitors for arm in result.arms],
        srm=result.srm,
        plan_check=result.plan_check,
        passed=not any(f.is_gating for f in flags),
        risk_flags=flags,
        analysis_settings=result.analysis_settings,
    )


__all__ = ["withheld"]
