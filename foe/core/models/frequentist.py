"""Frequentist, Boschloo, and decision-risk result models."""

from typing import Optional, Tuple
from pydantic import BaseModel, Field, ConfigDict

from foe.core.models.common import AlternativeHypothesis


class FrequentistResult(BaseModel):
    """
    Standardized output for a single variant comparison.
    The Engine returns a List[FrequentistResult] for multi-variant tests.
    """

    model_config = ConfigDict(frozen=True)

    variant_label: str
    control_label: str
    conversion_rate: float
    standard_error: float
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
            "One-sided tests produce an unbounded interval: GREATER yields "
            "(lower, inf) and LESS yields (-inf, upper)."
        ),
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


class BoschlooResult(BaseModel):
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
            "Newcombe hybrid-score interval for absolute_diff at the same alpha. "
            "Not an inversion of Boschloo's test, so in rare borderline cases it "
            "can disagree with is_significant. One-sided tests produce an "
            "unbounded side, as in FrequentistResult."
        ),
    )
    test_method: str = "boschloo_exact"
    ci_method: str = "newcombe_hybrid_score"
    conclusion: str


class DecisionRiskResult(BaseModel):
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
