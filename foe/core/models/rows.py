"""
Row results: the results that were plain dicts before FOE 3.0 (roadmap item A4a).

Lin's adjustment, both SRM checks and both interaction methods return these models, one per
challenger, segment or model term. Field names are the former dict keys, so the JSON is
unchanged; in Python, ``row["p_value"]`` becomes ``row.p_value``.
"""

from typing import List, Optional, Union

from pydantic import Field

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion
from foe.core.models.flags import RiskFlags
from foe.core.models.settings import AnalysisSettings

# Variant labels come from the caller's data: strings, or integers.
Label = Union[str, int]

_SETTINGS = "How this result was computed (AnalysisSettings)."


class LinAdjustmentRow(FoeModel):
    """One challenger of ``run_lin_adjustment``."""

    variant: Label
    control: Label
    p_value: float
    alpha: float = Field(..., description="Level the comparison was decided at (after Dunnett's correction).")
    is_significant: bool
    absolute_lift: float
    relative_lift: Optional[float]
    ci: List[float]
    std_err: float
    ci_relative: Optional[List[float]]
    ci_relative_method: Optional[str]
    covariates: List[str] = Field(
        default_factory=list,
        description=(
            "The regression's covariates: the columns given, then a '<column> missing' "
            "indicator for each column with missing values (missing='indicator')."
        ),
    )
    variance_ratio: Optional[float] = Field(
        default=None,
        description=(
            "Variance of the adjusted test over the unadjusted one's, for reference: below 1 "
            "the adjustment gained precision, above 1 it cost more than the covariates explain. "
            "Continuous outcomes: std_err squared over the unpooled variance of the difference of "
            "means. Binary outcomes: the score's variance at no effect over the two-sample score "
            "test's. None when either is undefined."
        ),
    )
    covariate_imbalance_p_value: Optional[float] = Field(
        default=None,
        description=(
            "p-value of the check that the covariates' means are equal across all arms "
            "(Mahalanobis distance with the covariance of all rows, chi-square); below 0.001 "
            "the rows carry covariate_imbalance. The same on every row. None without covariate "
            "variation."
        ),
    )
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettings = Field(..., description=_SETTINGS)
    schema_version: SchemaVersion = SCHEMA_VERSION


class MLAdjustmentRow(LinAdjustmentRow):
    """
    One challenger of ``run_ml_adjustment``: the fields of ``LinAdjustmentRow`` for the regression on
    the out-of-fold prediction. ``covariates`` names the regression's covariates (the prediction
    first) and ``covariate_imbalance_p_value`` is the check on the model's inputs.
    """

    model_inputs: List[str] = Field(
        ...,
        description=(
            "The prediction model's inputs: the columns given, each followed by a '<column> "
            "missing' indicator when it has missing values."
        ),
    )
    prediction_r2: Optional[float] = Field(
        ...,
        description=(
            "Share of the outcome's variance the out-of-fold predictions explain, over all rows "
            "used: 1 - SSE / SST. Near or below 0 the model found nothing that carries over to new "
            "users. The same on every row. None when the outcome does not vary."
        ),
    )


class SrmCheck(FoeModel):
    """``SRMEngine.calculate_chi_squared``."""

    p_value: float
    is_mismatch: bool
    severity: float
    conclusion: str
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettings = Field(..., description=_SETTINGS)
    schema_version: SchemaVersion = SCHEMA_VERSION


class SrmSegmentRow(FoeModel):
    """One segment of ``SRMEngine.diagnose_segments``."""

    dimension: str
    segment: str
    total_segment_visitors: int
    p_value: float
    severity: float
    status: str
    conclusion: str
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettings = Field(..., description=_SETTINGS)
    schema_version: SchemaVersion = SCHEMA_VERSION


class InteractionTerm(FoeModel):
    """One model term of ``InteractionEngine.run_interaction_analysis``."""

    term: str
    raw_term: str
    is_interaction: bool
    coefficient: float
    std_err: float
    z_score: float
    p_value: float
    is_significant: bool
    conclusion: str
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettings = Field(..., description=_SETTINGS)
    schema_version: SchemaVersion = SCHEMA_VERSION


class InteractionScreenTerm(FoeModel):
    """One interaction term of ``InteractionEngine.screen_pairwise_interactions``."""

    term: str
    raw_term: str
    coefficient: float
    std_err: float
    z_score: float
    p_value: float
    is_interaction: bool
    test_pair: List[str]
    pair_chi2: float
    pair_df: int
    pair_p_value: float
    q_value: float
    is_significant: bool
    conclusion: str
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettings = Field(..., description=_SETTINGS)
    schema_version: SchemaVersion = SCHEMA_VERSION


__all__ = [
    "InteractionScreenTerm",
    "InteractionTerm",
    "LinAdjustmentRow",
    "SrmCheck",
    "SrmSegmentRow",
]
