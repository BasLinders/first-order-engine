"""
Verdicts of the sensitivity checks of ``analyze()`` (roadmap item C1.1; design note
docs/dev/design/primary-analysis.md, sections 3 and 4).

A verdict says what one method's comparison shows for one challenger, judged at the primary's
one-tail level so that methods with different native levels can be compared.
"""

from enum import Enum

from pydantic import Field

from foe.core.models.base import FoeModel
from foe.core.models.recommendation import Evidence


class VerdictKind(str, Enum):
    """What a comparison shows at the primary's one-tail level."""

    BENEFIT = "benefit"
    HARM = "harm"
    NONE = "none"
    UNTESTABLE = "untestable"


class Verdict(FoeModel):
    """One challenger's verdict from a sensitivity check, next to the primary's."""

    variant: str
    verdict: VerdictKind = Field(..., description="The sensitivity method's verdict.")
    primary_verdict: VerdictKind = Field(...,
                                         description="The primary's verdict, same level.")
    agrees: bool = Field(
        ...,
        description=(
            "verdict equals primary_verdict; True when either is untestable "
            "(insufficient_variance), which is not compared."
        ),
    )
    tail_level: float = Field(
        ..., gt=0.0, lt=1.0, description="The primary's one-sided error per comparison (tau)."
    )
    evidence: Evidence = Field(
        ..., description="The sensitivity method's value the verdict rests on, with its path."
    )


__all__ = ["Verdict", "VerdictKind"]
