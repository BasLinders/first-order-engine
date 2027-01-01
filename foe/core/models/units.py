"""The result of ``check_units`` (roadmap item A8; design note docs/dev/design/aa-checks.md)."""

from enum import Enum
from typing import List, Optional

from pydantic import Field

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion
from foe.core.models.flags import RiskFlags
from foe.core.models.settings import AnalysisSettings


class VariantsSeen(FoeModel):
    """How many units were seen in exactly these variants."""

    variants: List[str] = Field(..., min_length=1,
                                description="In the order of the check's.")
    units: int = Field(..., ge=0)


class ArmUnits(FoeModel):
    """One variant's rows and units. A unit seen in several variants counts in each."""

    variant: str
    rows: Optional[int] = Field(
        default=None, ge=0,
        description="Rows of the variant, blank unit ids included. None from counts.",
    )
    units: int = Field(..., ge=0, description="Distinct units seen in the variant.")
    cross_arm_units: int = Field(
        ..., ge=0, description="Of those, the units also seen in another variant."
    )
    duplicate_units: Optional[int] = Field(
        default=None, ge=0,
        description="Of those, the units with more than one row in the variant. None from counts.",
    )
    blank_unit_rows: Optional[int] = Field(
        default=None, ge=0, description="Rows without a unit id. None from counts."
    )


class BlankOutcomeTest(str, Enum):
    """
    The test behind a ``BlankOutcomes`` p-value.

    CHI_SQUARE
        Pearson's chi-square test, when every expected count is at least 5.
    EXACT
        Boschloo's exact test of each variant against the others together, Bonferroni-corrected
        with three or more variants. With few missing values and unequal variants the chi-square test
        rejects too often.
    """

    CHI_SQUARE = "chi_square"
    EXACT = "exact"


class BlankOutcomes(FoeModel):
    """
    Whether one outcome is missing equally often in every variant: a test of independence of
    variant and missingness. It counts units, a unit as missing when any of its rows is, and leaves
    out units seen in several variants, whose variant is not clear.
    """

    outcome: str
    units: List[int] = Field(...,
                             description="Units per variant, in the order of ``variants``.")
    blank_units: List[int] = Field(...,
                                   description="Of those, units with a missing value.")
    test: BlankOutcomeTest
    statistic: float = Field(..., ge=0.0, description="Pearson's chi-square statistic.")
    p_value: float = Field(..., ge=0.0, le=1.0)
    is_imbalanced: bool = Field(...,
                                description="p_value below analysis_settings.alpha.")


class UnitCheck(FoeModel):
    """
    What the data say about the assignment of units (users): units in several variants, repeated
    units, rows without an id and outcomes missing more often in one variant. The check removes
    nothing. From counts (``check_unit_counts``) only the units in several variants are known, and
    the fields on rows are None.
    """

    variants: List[str] = Field(..., min_length=2)
    rows: Optional[int] = Field(default=None, ge=0, description="Rows given.")
    other_rows: Optional[int] = Field(
        default=None, ge=0,
        description="Rows without a variant or with one not in variants; not checked.",
    )
    units: int = Field(..., ge=0, description="Distinct units seen in some variant.")
    arms: List[ArmUnits] = Field(..., description="One per variant, in order.")
    seen: List[VariantsSeen] = Field(
        ..., description="Units per combination of variants seen; every unit is in exactly one."
    )
    cross_arm_units: int = Field(..., ge=0,
                                 description="Units seen in two or more variants.")
    cross_arm_share: float = Field(..., ge=0.0, le=1.0,
                                   description="cross_arm_units / units.")
    duplicate_units: Optional[int] = Field(
        default=None, ge=0, description="Units with more than one row in one variant."
    )
    largest_unit_rows: Optional[int] = Field(
        default=None, ge=0,
        description="Rows of the unit with the most; very many can be a placeholder id.",
    )
    blank_unit_rows: Optional[int] = Field(
        default=None, ge=0, description="Rows of a variant without a unit id."
    )
    blank_outcomes: List[BlankOutcomes] = Field(
        default_factory=list, description="One per outcome column given."
    )
    conclusion: str
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettings
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION, description="Result contract version; see docs/stability.md."
    )


__all__ = ["ArmUnits", "BlankOutcomeTest", "BlankOutcomes", "UnitCheck", "VariantsSeen"]
