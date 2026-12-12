"""Sequential testing models."""

import datetime
from typing import Optional
from pydantic import Field, ConfigDict, model_validator

from foe.core.models.base import FoeModel


class SequentialDataPoint(FoeModel):
    """A single time-series data point for sequential testing algorithms."""

    model_config = ConfigDict(frozen=True)

    date: datetime.date
    variant_name: str
    visitors: int = Field(..., ge=0)
    conversions: int = Field(..., ge=0)

    @model_validator(mode="after")
    def check_conversions_within_visitors(self) -> "SequentialDataPoint":
        if self.conversions > self.visitors:
            raise ValueError(
                f"conversions ({self.conversions}) cannot exceed "
                f"visitors ({self.visitors}) for variant '{self.variant_name}' "
                f"on {self.date}."
            )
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
