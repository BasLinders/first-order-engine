"""Bayesian result model."""

from typing import List, Optional, Tuple
from pydantic import Field, ConfigDict

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion
from foe.core.models.bayesian_options import MeanRoute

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
            "Kish effective sample size of the lift-prior importance weights, a "
            "diagnostic of the weights. For the Monte Carlo error of a probability "
            "use its _mc_se field."
        ),
    )
    prob_beat_control_mc_se: Optional[float] = Field(
        default=None,
        description=(
            "Monte Carlo standard error of prob_beat_control (self-normalised "
            "importance sampling); mc_margin(se=...) turns it into a margin."
        ),
    )
    prob_being_best_mc_se: Optional[float] = Field(
        default=None, description="Monte Carlo standard error of prob_being_best."
    )
    n_samples: Optional[int] = Field(
        default=None,
        description=(
            "Monte Carlo draws used: n_samples, or more under a MixtureLiftPrior, where the "
            "engine adds draws until prob_beat_control_mc_se is at most 0.005 (up to ten "
            "times n_samples)."
        ),
    )
    prior_alphas: Optional[List[float]] = Field(
        default=None,
        description=(
            "Each arm's Beta prior alpha, history included; for means, the prior of the share "
            "of units with a positive value on the route lognormal per visitor, else None."
        ),
    )
    prior_betas: Optional[List[float]] = Field(
        default=None, description="Each arm's Beta prior beta, history included."
    )
    ci_relative: Optional[Tuple[float, float]] = Field(
        default=None,
        description=(
            "Equal-tailed posterior interval of the relative lift (challenger / control - 1) "
            "at credible_level: the weighted quantiles of the draws. For means, the lift of "
            "the means."
        ),
    )
    ci_diff: Optional[Tuple[float, float]] = Field(
        default=None,
        description=(
            "Equal-tailed posterior interval of the difference (challenger - control) at "
            "credible_level."
        ),
    )
    credible_level: Optional[float] = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description=(
            "Level of ci_relative and ci_diff: 0.95 ** (1 / k) for k challengers, so each tail "
            "holds (1 - credible_level) / 2, as the fixed method's interval at alpha 0.05 "
            "with the Sidak split."
        ),
    )
    route: Optional[MeanRoute] = Field(
        default=None,
        description=(
            "Bayesian model of means: the model used (normal on the values, or the hurdle "
            "model on the logs of the positive values). None for conversions."
        ),
    )
    biz_case: Optional[BusinessCaseInput] = None
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettingsField
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION,
        description="Version of the result contract; see docs/stability.md.",
    )
