"""
Metric roles, corrections across metrics and guardrails (roadmap item B3; derivation note
docs/dev/derivations/metric-roles-rope.md).

A ``MetricSpec`` names a metric's role (primary, secondary or guardrail), its direction and, for a
guardrail, its margin. ``MetricEffect`` is one challenger's effect on one metric as FOE reads it
from any engine's result: the estimate, the interval with the one-sided level of each end, the
two-sided p-value and, from the mixture sequential test, the e-value. ``SecondaryMetric`` and
``GuardrailMetric`` are what ``analyze()`` reports for each secondary and guardrail metric.

The region of practical equivalence (roadmap item B4; note section 6): ``RopeSettings`` holds the
ROPE [low, high] of the primary metric, a ``MetricSpec`` of a secondary its own; ``RopeStatus``
places a challenger's interval against it, and ``PrimaryRope`` reports the primary's statuses.
"""

import math
from enum import Enum
from typing import List, Optional, Tuple

from pydantic import Field, model_validator

from foe.core.models.base import FoeModel
from foe.core.models.flags import RiskFlags


class MetricRole(str, Enum):
    """What a metric is for in the decision."""

    PRIMARY = "primary"
    SECONDARY = "secondary"
    GUARDRAIL = "guardrail"


class MetricDirection(str, Enum):
    """Whether a higher value of the metric is better."""

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


class EffectScale(str, Enum):
    """The scale of an effect: challenger minus control, or relative to the control."""

    DIFFERENCE = "difference"
    RELATIVE = "relative"


class GuardrailOutcome(str, Enum):
    """A guardrail's outcome for one challenger, from its interval against -margin."""

    REGRESSED = "regressed"
    NON_INFERIOR = "non_inferior"
    INCONCLUSIVE = "inconclusive"


class RopeStatus(str, Enum):
    """
    Where an effect's interval [L, U] lies against the ROPE [low, high] (note section 6.1):
    above it (L > high), below it (U < low), inside it (low < L and U < high), or not
    determined at this sample.
    """

    ABOVE_ROPE = "above_rope"
    INSIDE = "inside"
    BELOW_ROPE = "below_rope"
    INCONCLUSIVE = "inconclusive"


def _check_rope(low: float, high: float, what: str) -> None:
    if not (math.isfinite(low) and math.isfinite(high)) or not low < 0.0 < high:
        raise ValueError(f"{what} needs finite limits with low < 0 < high; got ({low}, {high}).")


class RopeSettings(FoeModel):
    """
    The region of practical equivalence of the primary metric: effects between ``low`` and
    ``high`` count as negligible, on ``scale`` (-0.02 and 0.02 on the relative scale: within 2%
    of the control's value). Set before the data.
    """

    low: float = Field(..., description="Lower limit, below 0.")
    high: float = Field(..., description="Upper limit, above 0.")
    scale: EffectScale = Field(
        default=EffectScale.RELATIVE, description="Scale of the limits: relative or difference."
    )

    @model_validator(mode="after")
    def _limits(self) -> "RopeSettings":
        _check_rope(self.low, self.high, "the ROPE")
        return self


class MetricSpec(FoeModel):
    """
    One metric's role, direction and, for a guardrail, its margin: the largest loss that still
    counts as no loss, on ``scale`` (0.02 with the relative scale: 2% of the control's value).
    """

    name: str = Field(..., min_length=1)
    role: MetricRole
    direction: MetricDirection = MetricDirection.HIGHER_IS_BETTER
    margin: Optional[float] = Field(
        default=None, gt=0.0, description="Guardrails only: the margin m > 0, on scale."
    )
    scale: EffectScale = Field(
        default=EffectScale.RELATIVE, description="Scale of the effect, the margin and the ROPE."
    )
    rope: Optional[Tuple[float, float]] = Field(
        default=None,
        description=(
            "Secondaries only: the ROPE (low, high), low < 0 < high, on scale and in the "
            "metric's direction (B4)."
        ),
    )

    @model_validator(mode="after")
    def _margin_for_guardrails(self) -> "MetricSpec":
        if self.role == MetricRole.GUARDRAIL:
            if self.margin is None or not math.isfinite(self.margin):
                raise ValueError(f"guardrail {self.name!r} needs a finite margin > 0.")
        elif self.margin is not None:
            raise ValueError(f"{self.role.value} metric {self.name!r} takes no margin.")
        if self.rope is not None:
            if self.role != MetricRole.SECONDARY:
                raise ValueError(
                    f"{self.role.value} metric {self.name!r} takes no rope: a ROPE is for "
                    "secondaries (the primary's is analyze(rope=...))."
                )
            _check_rope(self.rope[0], self.rope[1], f"the ROPE of {self.name!r}")
        return self


class MetricEffect(FoeModel):
    """
    One challenger's effect on one metric, in the metric's direction: for a lower-is-better
    metric the estimate is negated and the interval negated and swapped, so a positive effect is
    always a benefit. ``field`` names where in the source result the numbers come from.
    """

    variant: str
    control: str
    scale: EffectScale
    estimate: Optional[float] = Field(
        default=None, description="Point estimate on scale; None when the result has none."
    )
    ci: Optional[Tuple[float, float]] = Field(
        default=None, description="The result's interval on scale; None when it reports none."
    )
    alpha_side: Optional[float] = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description=(
            "One-sided error of each finite end of ci: alpha / 2 for a two-sided interval at "
            "1 - alpha, alpha for a one-sided one."
        ),
    )
    p_value: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Two-sided p-value, unadjusted; None when the result has none (Bayesian).",
    )
    e_value: Optional[float] = Field(
        default=None, ge=0.0,
        description="The mixture likelihood ratio at the last look (mixture sequential test).",
    )
    field: str = Field(..., description="Path of the source in the result, e.g. '[0].ci_relative'.")

    @model_validator(mode="after")
    def _interval(self) -> "MetricEffect":
        if self.ci is not None:
            low, high = self.ci
            if math.isnan(low) or math.isnan(high) or low > high:
                raise ValueError(f"ci must be an ordered pair of numbers, got {self.ci}.")
            if self.alpha_side is None:
                raise ValueError("an interval needs alpha_side.")
        return self


class SecondaryMetric(FoeModel):
    """
    One secondary metric: its effect per challenger and the p-values after the correction across
    the secondary family (every secondary metric and challenger together).
    """

    name: str
    direction: MetricDirection
    scale: EffectScale
    effects: List[MetricEffect] = Field(..., min_length=1, description="One per challenger.")
    adjusted_p_values: List[Optional[float]] = Field(
        ...,
        description=(
            "After the correction across the family; None for an effect without a p-value "
            "(it is reported, not tested)."
        ),
    )
    significant: List[Optional[bool]] = Field(
        ..., description="adjusted p-value at most alpha; None without a p-value."
    )
    rope: Optional[Tuple[float, float]] = Field(
        default=None, description="The spec's ROPE on scale; None without one."
    )
    rope_status: Optional[List[RopeStatus]] = Field(
        default=None,
        description="Per challenger, the interval against the ROPE; None without a ROPE.",
    )
    risk_flags: RiskFlags

    @model_validator(mode="after")
    def _lengths(self) -> "SecondaryMetric":
        n = len(self.effects)
        if len(self.adjusted_p_values) != n or len(self.significant) != n:
            raise ValueError("adjusted_p_values and significant need one entry per effect.")
        if (self.rope is None) != (self.rope_status is None):
            raise ValueError("rope and rope_status come together.")
        if self.rope_status is not None and len(self.rope_status) != n:
            raise ValueError("rope_status needs one entry per effect.")
        return self


class GuardrailMetric(FoeModel):
    """
    One guardrail: per challenger, its outcome from the interval's lower end (non_inferior
    above -margin) and upper end (regressed below -margin), each a one-sided test at
    ``alpha``, and harm_shown when the upper end is below 0.
    """

    name: str
    direction: MetricDirection
    scale: EffectScale
    margin: float = Field(..., gt=0.0)
    alpha: float = Field(
        ..., gt=0.0, lt=1.0,
        description="One-sided level of each outcome: the largest alpha_side of the effects.",
    )
    effects: List[MetricEffect] = Field(..., min_length=1, description="One per challenger.")
    outcomes: List[GuardrailOutcome] = Field(..., description="One per challenger.")
    harm_shown: List[bool] = Field(
        ..., description="The interval's upper end is below 0: the metric got worse."
    )
    risk_flags: RiskFlags

    @model_validator(mode="after")
    def _lengths(self) -> "GuardrailMetric":
        n = len(self.effects)
        if len(self.outcomes) != n or len(self.harm_shown) != n:
            raise ValueError("outcomes and harm_shown need one entry per effect.")
        return self


class PrimaryRope(FoeModel):
    """
    The primary metric's ROPE and, per challenger, the effect it was judged on (the
    comparison's interval on the ROPE's scale) and its status (note section 6).
    """

    low: float
    high: float
    scale: EffectScale
    effects: List[MetricEffect] = Field(..., min_length=1, description="One per challenger.")
    statuses: List[RopeStatus] = Field(..., description="One per challenger.")

    @model_validator(mode="after")
    def _lengths(self) -> "PrimaryRope":
        _check_rope(self.low, self.high, "the ROPE")
        if len(self.statuses) != len(self.effects):
            raise ValueError("statuses needs one entry per effect.")
        return self


__all__ = [
    "EffectScale",
    "GuardrailMetric",
    "GuardrailOutcome",
    "MetricDirection",
    "MetricEffect",
    "MetricRole",
    "MetricSpec",
    "PrimaryRope",
    "RopeSettings",
    "RopeStatus",
    "SecondaryMetric",
]
