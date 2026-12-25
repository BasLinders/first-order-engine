"""
The recommendation of an analysis (roadmap item A2; design note
docs/dev/design/recommendation.md).

``Recommendation`` turns an ``AnalysisResult`` into one action from a closed set, the
challengers it applies to, one action per challenger, and the evidence behind each: values
copied from the result, each naming the field it comes from. It computes no new statistic.
"""

from enum import Enum
from typing import List, Optional

from pydantic import Field

from foe.core.models.base import FoeModel
from foe.core.models.flags import RiskFlags

# "2" (C1.2): stopped_before_plan on a fixed or exact primary gives continue_collecting_data.
# "3" (C1.19): also when the plan's method is fixed or exact, whatever method was used.
# "4" (B3): guardrails: ship needs every guardrail non_inferior; an inconclusive one gives
# continue_collecting_data, a regressed one do_not_ship (stop_and_rollback when sequential).
# Also in "4" (B4, released together with B3): with a ROPE, a ship inside it is do_not_ship, and
# a challenger neither shipped nor harmful whose interval is inside it is do_not_ship
# (practically equivalent).
RULE_VERSION = "4"


class RecommendedAction(str, Enum):
    """What the analysis supports doing. The value is the code JSON carries."""

    SHIP = "ship"
    CONTINUE_COLLECTING_DATA = "continue_collecting_data"
    DO_NOT_SHIP = "do_not_ship"
    STOP_AND_ROLLBACK = "stop_and_rollback"
    INVESTIGATE_DATA_QUALITY = "investigate_data_quality"


class EvidenceKind(str, Enum):
    """The kind of value a piece of evidence copies from the result."""

    P_VALUE = "p_value"
    PROBABILITY_BEATS_CONTROL = "probability_beats_control"
    RELATIVE_CI_LOW = "relative_ci_low"
    DIFF_CI_LOW = "diff_ci_low"
    DIFF_CI_HIGH = "diff_ci_high"
    LLR = "llr"
    Z_SCORE = "z_score"
    STATUS = "status"
    ALWAYS_VALID_P_VALUE = "always_valid_p_value"
    REPEATED_P_VALUE = "repeated_p_value"
    GUARDRAIL_CI_LOW = "guardrail_ci_low"
    GUARDRAIL_CI_HIGH = "guardrail_ci_high"
    ROPE_STATUS = "rope_status"
    ROPE_CI_LOW = "rope_ci_low"
    ROPE_CI_HIGH = "rope_ci_high"


class Evidence(FoeModel):
    """One value of the result that the action rests on, and what it was compared with."""

    kind: EvidenceKind
    value: Optional[float] = Field(
        default=None, description="The number, copied from the result; None for kind status."
    )
    status: Optional[str] = Field(
        default=None,
        description=(
            "The look's status for kind status, the ROPE status for kind rope_status; None "
            "otherwise."
        ),
    )
    threshold: Optional[float] = Field(
        default=None,
        description=(
            "What the value was compared with: alpha per comparison, probability level, "
            "boundary, a guardrail's -margin or the ROPE limit an interval end was compared "
            "with; None when there is no comparison (an interval limit, a status)."
        ),
    )
    field: str = Field(
        ...,
        description=(
            "Path of the source field in the AnalysisResult, e.g. 'comparisons[0].p_value', "
            "'comparisons[1].looks[4].llr', 'guardrails[0].effects[1].ci[0]' or "
            "'rope.effects[0].ci[1]'."
        ),
    )


class VariantRecommendation(FoeModel):
    """The action for one challenger, from its own comparison."""

    variant: str
    action: RecommendedAction = Field(
        ..., description="Never investigate_data_quality: that is decided for the whole result."
    )
    harm_shown: bool = Field(
        ...,
        description=(
            "The comparison shows the challenger's rate below the control's, whatever the "
            "action. What to do about it (for example rolling back) is the caller's decision."
        ),
    )
    evidence: List[Evidence] = Field(default_factory=list)


class Recommendation(FoeModel):
    """
    The action an ``AnalysisResult`` supports (roadmap item A2). ``by_variant`` holds one
    action per challenger; ``action`` combines them: a gating flag first
    (investigate_data_quality), then ship, stop_and_rollback, continue_collecting_data and
    do_not_ship.
    """

    action: RecommendedAction
    variants: List[str] = Field(
        default_factory=list,
        description=(
            "The challengers the action applies to; for ship ordered by observed rate, highest "
            "first (not a ranking: challengers are not compared with each other). Empty for "
            "investigate_data_quality."
        ),
    )
    rationale: str = Field(..., description="Text for people, generated from the evidence.")
    by_variant: List[VariantRecommendation] = Field(
        ..., min_length=1, description="One per challenger, in arm order."
    )
    blocking_flags: RiskFlags = Field(
        default_factory=list, description="Gating flags that forced investigate_data_quality."
    )
    caveats: RiskFlags = Field(
        default_factory=list,
        description="The result's diagnostic flags, carried for the reader; they do not change "
        "the action, except stopped_before_plan when the used or the planned method is fixed or "
        "exact, and guardrail_inconclusive, which holds a ship.",
    )
    rule_version: str = Field(
        default=RULE_VERSION, description="Version of the decision rules; bumped when one changes."
    )


__all__ = [
    "RULE_VERSION",
    "Evidence",
    "EvidenceKind",
    "Recommendation",
    "RecommendedAction",
    "VariantRecommendation",
]
