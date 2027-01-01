"""
Non-compliance: the effect on the users who received the change (roadmap item C2.4; derivation
note docs/dev/derivations/exposure.md, section 3).

``Exposure`` gives, per arm, how many assigned users received the change and how many of them
converted. ``ComplierEffect`` is what ``analyze(exposure=...)`` reports: per challenger the
complier average causal effect, the ratio of the effect of assignment on the outcome to its effect
on exposure, with the interval that inverts the test of each value (Anderson-Rubin; Fieller's set
for that ratio). The test of no effect is the primary's test of the assigned users, so the
p-value is the primary comparison's.
"""

import math
from typing import List, Optional, Tuple

from pydantic import Field, model_validator

from foe.core.models.base import FoeModel


class Exposure(FoeModel):
    """
    Per arm, in the order of the variants (control first): ``exposed``, the assigned users who
    received the change, and ``exposed_conversions``, their conversions. Under one-sided
    non-compliance the control's ``exposed`` is 0.
    """

    exposed: List[int] = Field(..., min_length=2, description="Exposed users per arm.")
    exposed_conversions: List[int] = Field(
        ..., min_length=2, description="Conversions among the exposed users, per arm."
    )

    @model_validator(mode="after")
    def _counts(self) -> "Exposure":
        if len(self.exposed) != len(self.exposed_conversions):
            raise ValueError("exposed and exposed_conversions need one entry per arm.")
        for n, x in zip(self.exposed, self.exposed_conversions):
            if n < 0 or x < 0:
                raise ValueError("exposed counts must be non-negative.")
            if x > n:
                raise ValueError(
                    f"exposed_conversions {x} exceed the {n} exposed users of their arm."
                )
        return self


class ComplierEstimate(FoeModel):
    """
    One challenger's complier average causal effect against the control. ``ci`` is the set of
    effects the test does not reject at ``alpha_side`` a side; ``(-inf, inf)`` when the share of
    compliers is too uncertain to bound it (``ci_bounded`` false, ``weak_instrument``).
    """

    variant: str
    control: str
    estimate: Optional[float] = Field(
        default=None,
        description=(
            "Absolute effect on the compliers: the difference of conversion rates over the "
            "difference of exposure rates; None when the exposure rates are equal."
        ),
    )
    ci: Tuple[float, float] = Field(...,
                                    description="Interval for the absolute effect.")
    ci_bounded: bool = Field(..., description="False when ci is (-inf, inf).")
    wald_se: Optional[float] = Field(
        default=None, ge=0.0,
        description="Delta-method standard error of estimate, for reference; None with it.",
    )
    estimate_relative: Optional[float] = Field(
        default=None,
        description=(
            "Relative effect on the compliers: their conversion rate with the change over "
            "without, minus 1; None when the compliers' rate without it is not positive."
        ),
    )
    ci_relative: Tuple[float,
        float] = Field(..., description="Interval for the relative effect.")
    ci_relative_bounded: bool = Field(...,
                                      description="False when ci_relative is (-inf, inf).")
    complier_share: float = Field(
        ..., description="Exposure rate of the challenger minus the control's."
    )
    complier_rate_control: Optional[float] = Field(
        default=None, description="Compliers' conversion rate without the change (estimated)."
    )
    complier_rate_variant: Optional[float] = Field(
        default=None, description="Compliers' conversion rate with the change (estimated)."
    )
    first_stage_f: float = Field(
        ..., ge=0.0,
        description="(complier_share / its standard error)^2; ci is bounded when it exceeds z^2.",
    )
    p_value: float = Field(
        ..., ge=0.0, le=1.0, description="The primary comparison's p-value: the test of no effect."
    )
    alpha_side: float = Field(
        ..., gt=0.0, lt=1.0,
        description="One-sided error of each finite end: the primary's per-comparison level, "
                    "halved for a two-sided test.",
    )

    @model_validator(mode="after")
    def _intervals(self) -> "ComplierEstimate":
        for name in ("ci", "ci_relative"):
            low, high = getattr(self, name)
            if math.isnan(low) or math.isnan(high) or low > high:
                raise ValueError(f"{name} must be an ordered pair of numbers.")
        return self


class ComplierEffect(FoeModel):
    """
    The complier average causal effect of each challenger (``analyze(exposure=...)``). Valid
    under random assignment, the exclusion restriction (assignment acts only through exposure)
    and no defiers; the last holds by design when ``one_sided`` (nobody in the control exposed).
    """

    one_sided: bool = Field(..., description="True when no control user was exposed.")
    effects: List[ComplierEstimate] = Field(...,
                                            min_length=1, description="One per challenger.")


__all__ = ["ComplierEffect", "ComplierEstimate", "Exposure"]
