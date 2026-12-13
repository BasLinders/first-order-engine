"""Bayesian result model."""

from typing import List, Optional
from pydantic import Field, ConfigDict

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion

from foe.core.models.common import BusinessCaseInput
from foe.core.models.flags import RiskFlags
from foe.core.models.settings import AnalysisSettingsField


class BayesianResult(FoeModel):
    """Standardized output for a single Bayesian variant comparison."""

    model_config = ConfigDict(frozen=True)

    variant_label: str
    control_label: str
    prob_being_best: float
    prob_beat_control: float
    expected_uplift: float
    expected_loss: float
    conclusion: str
    effective_sample_size: Optional[float] = Field(
        default=None,
        description=(
            "Kish effective sample size of the lift-prior importance weights. "
            "Equals n_samples without a lift prior; a small fraction of "
            "n_samples means the estimates carry more Monte Carlo error."
        ),
    )
    n_samples: Optional[int] = None
    prior_alphas: Optional[List[float]] = None
    prior_betas: Optional[List[float]] = None
    biz_case: Optional[BusinessCaseInput] = None
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettingsField
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION,
        description="Version of the result contract; see docs/stability.md.",
    )
