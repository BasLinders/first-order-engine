"""Frequentist, Boschloo, and decision-risk result models."""

from typing import Optional, Tuple
from pydantic import Field, ConfigDict

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion

from foe.core.models.common import AlternativeHypothesis
from foe.core.models.flags import RiskFlags
from foe.core.models.settings import AnalysisSettingsField


class FrequentistResult(FoeModel):
    """
    Standardized output for a single variant comparison.
    The Engine returns a List[FrequentistResult] for multi-variant tests.
    """

    model_config = ConfigDict(frozen=True)

    variant_label: str
    control_label: str
    conversion_rate: float
    standard_error: float = Field(
        ...,
        description=(
            "Unpooled standard error of the difference, scaled by the reduction "
            "factor; a description of the estimate. run_synthesis's score test "
            "does not divide by it."
        ),
    )
    p_value: float = Field(..., ge=0.0, le=1.0)
    uplift: Optional[float] = Field(
        ...,
        description=(
            "Relative lift vs control. None when the control conversion rate is "
            "0, where relative lift is undefined."
        ),
    )
    is_significant: bool
    ci_diff: Tuple[float, float] = Field(
        ...,
        description=(
            "Confidence interval bounds for the difference (lower, upper). "
            "From run_synthesis, the skewness-corrected score interval that "
            "inverts its test. One-sided tests produce an unbounded interval: "
            "GREATER yields (lower, inf) and LESS yields (-inf, upper)."
        ),
    )
    ci_relative: Optional[Tuple[float, float]] = Field(
        default=None,
        description=(
            "Confidence interval for the relative lift (uplift), at the same "
            "alpha and direction as ci_diff; see ci_relative_method. From "
            "run_synthesis the skewness-corrected score interval for the ratio, "
            "lower limit -100% when the challenger has no conversions; from "
            "run_lin_adjustment Fieller's interval, None when the challenger "
            "mean is 0 and (-inf, inf) when the control mean is too imprecise "
            "to bound a ratio. None when uplift is None. Use this, not "
            "ci_diff / control rate, which undercovers."
        ),
    )
    ci_relative_method: Optional[str] = Field(
        default=None,
        description="'scas' or 'fieller'; None when ci_relative is None.",
    )
    conclusion: str = Field(
        ..., description="Definitive, UI-agnostic summary of the result"
    )
    lower_bound_diff: Optional[float] = None
    is_non_inferior: Optional[bool] = None
    warning: Optional[str] = Field(
        default=None,
        description=(
            "Set when the result relied on a fallback method, e.g. both arms at "
            "0% or 100% conversion, where the unpooled standard error is zero."
        ),
    )
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettingsField
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION,
        description="Version of the result contract; see docs/stability.md.",
    )


class BoschlooResult(FoeModel):
    """
    Output of BoschlooEngine for a single challenger-vs-control comparison.
    Separate from FrequentistResult so the exact test can evolve independently
    of the z-test contract.
    """

    model_config = ConfigDict(frozen=True)

    variant_label: str
    control_label: str
    control_rate: float
    conversion_rate: float
    absolute_diff: float = Field(..., description="conversion_rate - control_rate")
    uplift: Optional[float] = Field(
        ...,
        description=(
            "Relative lift (absolute_diff / control_rate). None when the control "
            "rate is 0, where relative lift is undefined."
        ),
    )
    p_value: float = Field(..., ge=0.0, le=1.0)
    alpha: float = Field(
        ..., description="Significance level used, Šidák-adjusted for A/B/n tests."
    )
    is_significant: bool
    ci_diff: Tuple[float, float] = Field(
        ...,
        description=(
            "Exact unconditional score interval for absolute_diff at the same "
            "alpha and direction (each tail at most alpha / 2 two-sided, up to "
            "accepted islands narrower than the limit search's step). It "
            "inverts the exact score test, not Boschloo's test, so in borderline "
            "cases it can disagree with is_significant. One-sided tests produce "
            "an unbounded side, as in FrequentistResult."
        ),
    )
    ci_relative: Optional[Tuple[float, float]] = Field(
        default=None,
        description=(
            "Exact unconditional score interval for uplift at the same alpha "
            "and direction, built like ci_diff. Defined with zero counts: lower "
            "limit -100% when the challenger has no conversions, upper limit "
            "+inf when the control has none."
        ),
    )
    ci_relative_method: Optional[str] = Field(
        default=None,
        description="'exact_unconditional_score'.",
    )
    test_method: str = "boschloo_exact"
    ci_method: str = "exact_unconditional_score"
    conclusion: str
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettingsField
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION,
        description="Version of the result contract; see docs/stability.md.",
    )


class DecisionRiskResult(FoeModel):
    """
    Output of foe.frequentist.risk.assess_risk: the false-positive and
    false-negative risk of one comparison, with the assumptions used, so a UI
    or export can state them ("prior 10%, power 80%").
    """

    model_config = ConfigDict(frozen=True)

    p_value: float = Field(..., ge=0.0, le=1.0)
    alternative: AlternativeHypothesis
    alpha: float = Field(..., gt=0.0, lt=1.0, description="Per-comparison alpha used.")
    power: float = Field(
        ..., gt=0.0, lt=1.0, description="Planned power at the pre-specified MDE."
    )
    prior: float = Field(
        ..., ge=0.0, le=1.0, description="P(H1): prior probability of a real effect."
    )
    is_significant: bool = Field(..., description="p_value < alpha.")
    fpr: float = Field(
        ...,
        description=(
            "Standard false-positive risk ('p <= alpha' approach): P(H0 | significant). "
            "Identical for every significant result at a given alpha, power and "
            "prior, so it is context, not evidence about this result."
        ),
    )
    fndr: float = Field(
        ..., description="False-negative discovery rate: P(H1 | not significant)."
    )
    fpr_at_p: Optional[float] = Field(
        default=None,
        description=(
            "False-positive risk at the observed p-value (Colquhoun 2017, "
            "'p-equals' approach). Weighs the strength of the evidence. None "
            "when the result is not significant."
        ),
    )
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettingsField
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION,
        description="Version of the result contract; see docs/stability.md.",
    )
