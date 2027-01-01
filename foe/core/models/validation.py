"""The result of ``analyze(validate_only=True)`` (roadmap item A7)."""

from typing import List, Optional

from pydantic import Field

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion
from foe.core.models.flags import RiskFlag, RiskFlags
from foe.core.models.methods import AnalysisMethod
from foe.core.models.plan import PlanCheck
from foe.core.models.rows import SrmCheck
from foe.core.models.sequential_options import MetricKind
from foe.core.models.settings import AnalysisSettings

# The flags about the data's adequacy, the design and the plan. The other flags of an analysis
# depend on its outcome (methods_disagree, guardrail_inconclusive, trigger_complement_effect, ...)
# and are withheld.
VALIDATION_FLAGS = frozenset({
    RiskFlag.SRM_DETECTED,
    RiskFlag.TRIGGER_IMBALANCE,
    RiskFlag.INSUFFICIENT_VARIANCE,
    RiskFlag.SPARSE_CONVERSIONS,
    RiskFlag.FIXED_HORIZON_PEEKING,
    RiskFlag.WEAK_INSTRUMENT,
    RiskFlag.METRIC_ADDED_POST_HOC,
    RiskFlag.METHOD_CHANGED,
    RiskFlag.ALPHA_CHANGED,
    RiskFlag.OPTIONS_CHANGED,
    RiskFlag.ARMS_CHANGED,
    RiskFlag.STOPPED_BEFORE_PLAN,
})


class AnalysisValidation(FoeModel):
    """
    What ``analyze(validate_only=True)`` reports: the call was accepted, with the sample ratio
    check, the plan check and the settings. It has no rate, effect, p-value or interval of any
    metric. A call that ``analyze()`` would refuse raises instead.
    """

    method: AnalysisMethod
    metric_kind: Optional[MetricKind] = Field(
        default=None, description="mean: a mean per visitor (values=...); None: a conversion rate."
    )
    variants: List[str] = Field(..., min_length=2, description="Control first.")
    visitors: List[int] = Field(..., min_length=2,
                                description="Visitors per variant, analysed.")
    srm: SrmCheck
    plan_check: Optional[PlanCheck] = Field(
        default=None, description="The call checked against its plan; None without a plan."
    )
    passed: bool = Field(
        ...,
        description=(
            "No gating flag in risk_flags. It does not mean that the plan is followed "
            "(plan_check) or that there is enough data."
        ),
    )
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettings = Field(
        ..., description="As the analysis would report them, with the same input_hash."
    )
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION, description="Result contract version; see docs/stability.md."
    )


__all__ = ["VALIDATION_FLAGS", "AnalysisValidation"]
