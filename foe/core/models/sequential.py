"""Sequential testing models."""

import datetime
from typing import Optional
from pydantic import Field, ConfigDict, model_validator

from foe.core.models.base import FoeModel
from foe.core.models.means import check_sums


class SequentialDataPoint(FoeModel):
    """
    One arm's cumulative counts at one date, for the sequential methods. For a mean per visitor
    (``analyze(values=...)``) also ``sum`` and ``sum_sq`` over the visitors' totals to date, with
    ``conversions`` the visitors with a positive total.
    """

    model_config = ConfigDict(frozen=True)

    date: datetime.date
    variant_name: str
    visitors: int = Field(..., ge=0)
    conversions: int = Field(..., ge=0)
    sum: Optional[float] = Field(
        default=None, allow_inf_nan=False,
        description="Sum of the visitors' totals to date; None for a conversion rate.",
    )
    sum_sq: Optional[float] = Field(
        default=None, ge=0.0, allow_inf_nan=False,
        description="Sum of each visitor's total to date, squared; None for a conversion rate.",
    )
    negative_units: int = Field(
        default=0, ge=0, description="Visitors with a negative total to date (refunds)."
    )

    @model_validator(mode="after")
    def check_conversions_within_visitors(self) -> "SequentialDataPoint":
        if self.conversions > self.visitors:
            raise ValueError(
                f"conversions ({self.conversions}) cannot exceed "
                f"visitors ({self.visitors}) for variant '{self.variant_name}' "
                f"on {self.date}."
            )
        return self

    @model_validator(mode="after")
    def check_sums_possible(self) -> "SequentialDataPoint":
        if (self.sum is None) != (self.sum_sq is None):
            raise ValueError("Give both sum and sum_sq, or neither.")
        if self.sum is not None:
            check_sums(f"Variant '{self.variant_name}' on {self.date}", self.visitors,
                       self.conversions, self.negative_units, self.sum, self.sum_sq)
        elif self.negative_units:
            raise ValueError("negative_units needs sum and sum_sq.")
        return self


class SequentialConfig(FoeModel):
    """Configuration for sequential boundary calculations."""

    model_config = ConfigDict(frozen=True)

    alpha: float = Field(default=0.05, gt=0.0, lt=1.0, description="Type I error rate.")
    # Renamed from 'beta' to avoid ambiguity with the Beta distribution
    # parameter (beta_prior) used elsewhere in the codebase.
    type_ii_error: float = Field(
        default=0.20, gt=0.0, lt=1.0, description="Type II error rate (1 - power)."
    )
    tau: float = Field(
        default=0.01,
        gt=0.0,
        description="mSPRT mixing variance, tau = MDE**2 (absolute MDE)",
    )
    num_variants: int = Field(default=1, ge=1)
    max_visitors: int = Field(default=10000, gt=0)
    p0: Optional[float] = Field(
        default=None,
        description="Base rate for one-sample tests",
    )
