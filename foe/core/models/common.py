"""Models shared across engines: hypothesis direction, experiment and business-case inputs."""

from enum import Enum
from typing import Dict, List, Optional
from pydantic import Field, ConfigDict, model_validator

from foe.core.models.base import FoeModel

from foe.core.validators import validate_experiment_data


class AlternativeHypothesis(str, Enum):
    """Matches the 'tail' logic; string-based for clean JSON serialization."""

    TWO_SIDED = "two-sided"
    GREATER = "greater"
    LESS = "less"


class BusinessCaseInput(FoeModel):
    """Inputs for Bayesian risk and business case assessment."""

    model_config = ConfigDict(frozen=True)

    # Dict safely maps variant labels to their AOVs over an API boundary.
    aovs: Dict[str, float] = Field(
        ..., description="Mapping of variant labels to Average Order Value"
    )
    runtime_days: int = Field(..., gt=0)
    projection_period: int = Field(
        default=183, gt=0, description="Projection period in days (default: 6 months)"
    )
    alpha_prior: float = Field(
        default=1.0, gt=0.0,
        description=(
            "Beta prior alpha for every arm's conversion rate in "
            "run_monetary_projection, used when no beta_prior argument is passed."
        ),
    )
    beta_prior: float = Field(
        default=1.0, gt=0.0,
        description=(
            "Beta prior beta for every arm's conversion rate in "
            "run_monetary_projection, used when no beta_prior argument is passed."
        ),
    )


class ExperimentInput(FoeModel):
    """The raw data and settings of an A/B/n conversion test."""

    model_config = ConfigDict(frozen=True)

    visitors: List[int] = Field(
        ..., description="List of visitor counts per variant", min_length=2
    )
    conversions: List[int] = Field(
        ..., description="List of conversion counts per variant", min_length=2
    )
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    reduction_factor: float = Field(
        default=1.0,
        description=(
            "Variance scaling factor φ for the tested difference of the counts. "
            "Above 1.0 it inflates standard errors (overdispersion); take it from "
            "calculate_aggregate_variance_factor's reduction_factor (never below "
            "1.0). A value below 1.0 shrinks them and is valid only when the "
            "variance of this difference really is smaller; a CUPED variance ratio "
            "is not such a value, because the counts are not adjusted (at a "
            "pre-period correlation of 0.7 a nominal 5% test rejects 16% of the "
            "time). To use a pre-period covariate, analyse user-level data with "
            "run_lin_adjustment."
        ),
    )
    labels: Optional[List[str]] = Field(
        default=None,
        description="Names of the variants (e.g., ['Control', 'Treatment'])"
    )
    biz_case: Optional[BusinessCaseInput] = Field(
        default=None,
        description="Optional business case for monetary risk projections (Bayesian only)"
    )
    look_id: Optional[str] = Field(
        default=None,
        description=(
            "Your identifier for this look at the data (a date, 'look-3', a run "
            "id), echoed in analysis_settings. Set it only when the data are "
            "analysed more than once: a fixed-horizon test then gets the "
            "fixed_horizon_peeking flag."
        ),
    )

    @model_validator(mode="after")
    def check_statistical_soundness(self) -> "ExperimentInput":
        # ValueError is converted to a clean 422 API error.
        validate_experiment_data(self.visitors, self.conversions)
        return self
