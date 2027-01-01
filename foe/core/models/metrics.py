"""
Metric roles, corrections across metrics and guardrails (roadmap item B3; derivation note
docs/dev/derivations/metric-roles-rope.md).

A ``MetricSpec`` names a metric's role (primary, secondary or guardrail), its direction and, for a
guardrail, its margin. ``MetricEffect`` is one challenger's effect on one metric as FOE reads it
from any engine's result: the estimate, the interval with the one-sided level of each end, the
two-sided p-value and, from the mixture sequential test, the e-value. ``SecondaryMetric`` and
``GuardrailMetric`` are what ``analyze()`` reports for each secondary and guardrail metric.

The region of practical equivalence (roadmap item B4, note section 6): ``RopeSettings`` holds the
limits [low, high] of the effects that are too small to matter, ``RopeStatus`` where a
challenger's interval lies against them, and ``RopeCheck`` the primary's statuses.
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


class MetricGate(str, Enum):
    """
    How the secondary metrics depend on the primary (roadmap item C2.2; derivation note
    docs/dev/derivations/multiplicity.md, section 5.2).

    ``serial``: the secondaries are tested only when every challenger's primary test rejects;
    the familywise error rate over the primary and the secondaries together is then at most
    alpha. ``none``: the secondaries are tested whatever the primary shows, each family at alpha
    on its own (up to 2 alpha over both).
    """

    SERIAL = "serial"
    NONE = "none"


class RopeStatus(str, Enum):
    """Where a challenger's interval [L, U] lies against the ROPE [low, high] (note section 6.1)."""

    ABOVE_ROPE = "above_rope"
    BELOW_ROPE = "below_rope"
    INSIDE = "inside"
    INCONCLUSIVE = "inconclusive"


class RopeSettings(FoeModel):
    """
    The region of practical equivalence: effects in [low, high] are too small to matter. Set
    before the data, with low < 0 < high, on ``scale`` (relative: -0.02 is 2% below the
    control's value).
    """

    low: float = Field(..., lt=0.0, description="Lower limit, below 0.")
    high: float = Field(..., gt=0.0, description="Upper limit, above 0.")
    scale: EffectScale = Field(
        default=EffectScale.RELATIVE, description="Scale of the limits and of the effects."
    )

    @model_validator(mode="after")
    def _finite(self) -> "RopeSettings":
        if not (math.isfinite(self.low) and math.isfinite(self.high)):
            raise ValueError("the ROPE's limits must be finite.")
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
        default=EffectScale.RELATIVE, description="Scale of the effect and of the margin."
    )
    rope: Optional[RopeSettings] = Field(
        default=None,
        description="Secondaries only: a ROPE on the metric, on the metric's scale.",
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
                    f"a ROPE in a MetricSpec is for secondary metrics; {self.name!r} is a "
                    f"{self.role.value} (the primary's ROPE is analyze(rope=...))."
                )
            if self.rope.scale != self.scale:
                raise ValueError(
                    f"metric {self.name!r}: the ROPE is on the {self.rope.scale.value} scale, "
                    f"the metric on the {self.scale.value} scale."
                )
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
    field: str = Field(...,
                       description="Path of the source in the result, e.g. '[0].ci_relative'.")

    @model_validator(mode="after")
    def _interval(self) -> "MetricEffect":
        if self.ci is not None:
            low, high = self.ci
            if math.isnan(low) or math.isnan(high) or low > high:
                raise ValueError(
                    f"ci must be an ordered pair of numbers, got {self.ci}.")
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
    effects: List[MetricEffect] = Field(..., min_length=1,
                                        description="One per challenger.")
    adjusted_p_values: List[Optional[float]] = Field(
        ...,
        description=(
            "After the correction across the family; None for an effect without a p-value "
            "(it is reported, not tested)."
        ),
    )
    significant: List[Optional[bool]] = Field(
        ...,
        description=(
            "adjusted p-value at most alpha, and the gate open; None without a p-value."
        ),
    )
    gated: bool = Field(
        default=False,
        description=(
            "True when the serial gate stopped the family: some challenger's primary test did "
            "not reject, so no secondary is significant. adjusted_p_values and rope_status are "
            "still reported."
        ),
    )
    rope_status: Optional[List[RopeStatus]] = Field(
        default=None,
        description="With a ROPE in the metric's spec: one status per challenger, uncorrected.",
    )
    risk_flags: RiskFlags

    @model_validator(mode="after")
    def _lengths(self) -> "SecondaryMetric":
        n = len(self.effects)
        if len(self.adjusted_p_values) != n or len(self.significant) != n:
            raise ValueError(
                "adjusted_p_values and significant need one entry per effect.")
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
    effects: List[MetricEffect] = Field(..., min_length=1,
                                        description="One per challenger.")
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


class RopeCheck(FoeModel):
    """
    The primary metric against its ROPE: per challenger, the effect read from the comparison
    and its status. ``inside`` claims practical equivalence, each side a one-sided test at
    ``alpha`` (two one-sided tests); ``above_rope`` and ``below_rope`` claim an effect larger
    than any negligible one.
    """

    low: float
    high: float
    scale: EffectScale
    alpha: Optional[float] = Field(
        default=None, gt=0.0, lt=1.0,
        description="One-sided level of each status: the largest alpha_side of the effects.",
    )
    effects: List[MetricEffect] = Field(..., min_length=1,
                                        description="One per challenger.")
    statuses: List[RopeStatus] = Field(
        ..., description="One per challenger; inconclusive when the effect has no interval."
    )

    @model_validator(mode="after")
    def _lengths(self) -> "RopeCheck":
        if len(self.statuses) != len(self.effects):
            raise ValueError("statuses need one entry per effect.")
        return self


__all__ = [
    "EffectScale",
    "GuardrailMetric",
    "GuardrailOutcome",
    "MetricDirection",
    "MetricEffect",
    "MetricRole",
    "MetricSpec",
    "RopeCheck",
    "RopeSettings",
    "RopeStatus",
    "SecondaryMetric",
]
