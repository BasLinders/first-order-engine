"""
The settings echo of every experiment result (roadmap item A5).

``AnalysisSettings`` records how a result was computed: every setting that
changes a number, as the engine used it (defaults filled in, alpha after
correction), a fingerprint of the data (``input_hash``, see
``foe.core.input_hash``), the caller's ``look_id`` and the FOE version.

Fields are ``None`` when they do not apply to the method. New fields are
added, as optional fields, with the roadmap item that gives them a value
(tau, folds, ROPE, margin, estimand, plan hash).
"""

from enum import Enum
from typing import Annotated, Any, List, Optional

from pydantic import Field

from foe.core.models.base import FoeModel
from foe.core.models.common import AlternativeHypothesis
from foe.core.models.continuous_options import AnalysisUnit, ContinuousApproach
from foe.core.models.methods import AnalysisMethod
from foe.core.models.sequential_options import GSDSpendingMethod
from foe.core.version import __version__


class Correction(str, Enum):
    """How ``alpha_per_comparison`` follows from ``alpha``."""

    NONE = "none"
    SIDAK = "sidak"
    BONFERRONI = "bonferroni"
    BENJAMINI_HOCHBERG = "benjamini_hochberg"


class BetaPriorSettings(FoeModel):
    """The Beta prior of every arm's conversion rate, before any history."""

    alpha: float
    beta: float


class LiftPriorSettings(FoeModel):
    """A normal prior on log-lift."""

    mean_log_lift: float
    std_log_lift: float


class HistorySettings(FoeModel):
    """History used as prior information, split between the arms by visitors."""

    conversions: int
    visitors: int
    weight: float


class AnalysisSettings(FoeModel):
    """
    How a result was computed: the settings as used, a fingerprint of the
    data, the caller's look identifier and the FOE version. ``None`` marks a
    setting the method does not use. See docs/stability.md.
    """

    input_hash: str = Field(
        ...,
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "SHA-256 of the data analysed, variant labels and column names "
            "excluded (64 lowercase hex digits). Format in docs/stability.md."
        ),
    )
    foe_version: str = Field(..., description="FOE release that computed the result.")
    look_id: Optional[str] = Field(
        default=None,
        description=(
            "The caller's identifier for this look at the data, echoed unchanged. "
            "On a fixed-horizon result it adds fixed_horizon_peeking."
        ),
    )
    alpha: Optional[float] = Field(
        default=None, description="Significance level as given, before correction."
    )
    alpha_per_comparison: Optional[float] = Field(
        default=None,
        description="Level each comparison was decided at, after correction.",
    )
    correction: Optional[Correction] = Field(
        default=None, description="How alpha_per_comparison follows from alpha."
    )
    alternative: Optional[AlternativeHypothesis] = None
    reduction_factor: Optional[float] = Field(
        default=None, description="Variance factor φ applied to the arm variances."
    )
    beta_prior: Optional[BetaPriorSettings] = None
    lift_prior: Optional[LiftPriorSettings] = Field(
        default=None,
        description=(
            "The lift prior used: the caller's, or the default N(0, 1) on log lift. "
            "None in results from FOE versions without a default."
        ),
    )
    history: Optional[HistorySettings] = Field(
        default=None, description="History given as prior information, as given."
    )
    n_samples: Optional[int] = Field(default=None, description="Monte Carlo draws.")
    seed: Optional[int] = Field(
        default=None,
        description="Seed that reproduces this call when passed back as seed=.",
    )
    power: Optional[float] = Field(
        default=None, description="Planned power at the pre-specified MDE."
    )
    prior_probability: Optional[float] = Field(
        default=None, description="P(H1): prior probability of a real effect."
    )
    expected_ratio: Optional[List[float]] = Field(
        default=None, description="Expected allocation weights, as given."
    )
    approach: Optional[ContinuousApproach] = None
    unit: Optional[AnalysisUnit] = None
    count_max_unique: Optional[int] = None
    count_max_unique_ratio: Optional[float] = None
    zero_inflation_threshold: Optional[float] = None
    tau: Optional[float] = Field(
        default=None, description="Mixing variance of the mixture sequential test (MDE²)."
    )
    type_ii_error: Optional[float] = Field(
        default=None, description="Type II error that sets the sequential futility boundary."
    )
    max_visitors: Optional[int] = Field(
        default=None, description="Planned visitors: the cap, or the group-sequential horizon."
    )
    spending_function: Optional[GSDSpendingMethod] = Field(
        default=None, description="Lan-DeMets spending function of a group-sequential test."
    )
    baseline_rate: Optional[float] = Field(
        default=None, description="Fixed baseline rate of a one-sample sequential test."
    )
    srm_alpha: Optional[float] = Field(
        default=None,
        description="Level of the sample ratio mismatch check that analyze() runs first.",
    )
    sensitivity_methods: Optional[List[AnalysisMethod]] = Field(
        default=None,
        description=(
            "Methods analyze() ran as sensitivity checks next to the primary, in order; "
            "None outside analyze() or when none were asked for."
        ),
    )
    plan_hash: Optional[str] = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the analysis plan analyze() was given; None without a plan.",
    )


ANALYSIS_SETTINGS_DESCRIPTION = (
    "How this result was computed: settings as used, input_hash, look_id and "
    "FOE version (AnalysisSettings). None only in JSON written before FOE 2.3."
)

# Field type for model results.
AnalysisSettingsField = Annotated[
    Optional[AnalysisSettings],
    Field(default=None, description=ANALYSIS_SETTINGS_DESCRIPTION),
]


def echo(input_hash: str, look_id: Optional[str] = None, **settings: Any) -> AnalysisSettings:
    """Builds the AnalysisSettings of one call, with this FOE version."""
    return AnalysisSettings(
        input_hash=input_hash, foe_version=__version__, look_id=look_id, **settings
    )


__all__ = [
    "AnalysisSettings",
    "BetaPriorSettings",
    "Correction",
    "LiftPriorSettings",
    "HistorySettings",
]
