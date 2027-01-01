"""
Triggered analysis and dilution (roadmap item C2.5; derivation note
docs/dev/derivations/exposure.md, section 4).

``analyze()`` runs on the triggered users' counts: the users for whom the change would show,
logged in every arm (in the control counterfactually). ``Dilution`` gives the counts of all
assigned users, so the result can carry ``DilutedEffect``: the site-wide effect of each challenger
(the triggered effect times the share triggered; Deng & Hu 2015, formula (1)), the check that
the share triggered is the same in every arm, and the test on the untriggered users.
"""

import math
from typing import List, Optional, Tuple

from pydantic import Field, model_validator

from foe.core.models.base import FoeModel


class Dilution(FoeModel):
    """
    All assigned users per arm, in the order of the variants (control first): ``visitors`` and
    their ``conversions``, triggered or not. The counts given to ``analyze()`` are the triggered
    users' and must fit inside these.
    """

    visitors: List[int] = Field(..., min_length=2,
                                description="Assigned users per arm.")
    conversions: List[int] = Field(
        ..., min_length=2, description="Conversions of all assigned users, per arm."
    )

    @model_validator(mode="after")
    def _counts(self) -> "Dilution":
        if len(self.visitors) != len(self.conversions):
            raise ValueError("visitors and conversions need one entry per arm.")
        for n, x in zip(self.visitors, self.conversions):
            if n <= 0 or x < 0:
                raise ValueError(
                    "every arm needs assigned users and non-negative conversions.")
            if x > n:
                raise ValueError(
                    f"conversions {x} exceed the {n} assigned users of their arm.")
        return self


class DilutedEstimate(FoeModel):
    """
    One challenger's site-wide effect against the control, from its triggered effect, and the
    comparison of the untriggered users. Valid when nobody untriggered is affected; the
    complement test checks it without proving it.
    """

    variant: str
    control: str
    trigger_rate: float = Field(
        ..., ge=0.0, le=1.0,
        description="Share triggered, pooled over the control and this challenger.",
    )
    triggered_effect: float = Field(
        ..., description="Difference of the triggered users' conversion rates."
    )
    estimate: float = Field(
        ..., description="Site-wide absolute effect: triggered_effect times trigger_rate."
    )
    se: float = Field(..., ge=0.0,
                      description="Delta-method standard error of estimate.")
    ci: Tuple[float, float] = Field(...,
                                    description="Interval for the site-wide absolute effect.")
    estimate_relative: Optional[float] = Field(
        default=None,
        description="estimate over the control's all-up conversion rate; None when that is 0.",
    )
    ci_relative: Tuple[float, float] = Field(
        ..., description="Interval for the relative effect (Fieller); (-inf, inf) when unbounded."
    )
    ci_relative_bounded: bool = Field(...,
                                      description="False when ci_relative is (-inf, inf).")
    alpha_side: float = Field(
        ..., gt=0.0, lt=1.0,
        description="One-sided error of each finite end: the primary's per-comparison level, "
                    "halved for a two-sided test.",
    )
    complement_effect: Optional[float] = Field(
        default=None,
        description="Difference of the untriggered users' conversion rates; None without any.",
    )
    complement_p_value: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Two-sided score test of the untriggered users; None without any.",
    )

    @model_validator(mode="after")
    def _intervals(self) -> "DilutedEstimate":
        for name in ("ci", "ci_relative"):
            low, high = getattr(self, name)
            if math.isnan(low) or math.isnan(high) or low > high:
                raise ValueError(f"{name} must be an ordered pair of numbers.")
        return self


class DilutedEffect(FoeModel):
    """
    The site-wide view of a triggered analysis (``analyze(dilution=...)``). ``imbalance_p_value``
    tests whether the share triggered is the same in every arm (chi-square test of independence);
    below ``imbalance_alpha`` the change itself moved who triggers, the triggered users differ
    between arms, and ``trigger_imbalance`` gates the result.
    """

    trigger_rates: List[float] = Field(..., min_length=2,
                                       description="Share triggered per arm.")
    imbalance_statistic: float = Field(..., ge=0.0)
    imbalance_p_value: float = Field(..., ge=0.0, le=1.0)
    imbalance_alpha: float = Field(..., gt=0.0, lt=1.0)
    effects: List[DilutedEstimate] = Field(...,
                                           min_length=1, description="One per challenger.")


__all__ = ["DilutedEffect", "DilutedEstimate", "Dilution"]
