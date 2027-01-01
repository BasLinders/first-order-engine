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

from pydantic import Field, model_validator

from foe.core.models.base import FoeModel
from foe.core.models.bayesian_options import MeanRoute
from foe.core.models.common import AlternativeHypothesis
from foe.core.models.continuous_options import AnalysisUnit, ContinuousApproach
from foe.core.models.metrics import MetricGate, RopeSettings
from foe.core.models.methods import AnalysisMethod
from foe.core.models.sequential_options import GSDSpendingMethod, MetricKind
from foe.core.version import __version__


class Correction(str, Enum):
    """
    A correction for multiple tests: across challengers, how ``alpha_per_comparison`` follows
    from ``alpha`` (``dunnett``: Dunnett's single-step test, roadmap item C2.1); across metrics
    (``metric_correction``), how the secondary family's p-values are adjusted (roadmap item B3).
    """

    NONE = "none"
    SIDAK = "sidak"
    BONFERRONI = "bonferroni"
    BENJAMINI_HOCHBERG = "benjamini_hochberg"
    HOLM = "holm"
    BENJAMINI_YEKUTIELI = "benjamini_yekutieli"
    E_BH = "e_bh"
    DUNNETT = "dunnett"


class BetaPriorSettings(FoeModel):
    """The Beta prior of every arm's conversion rate, before any history."""

    alpha: float
    beta: float


class LiftPriorSettings(FoeModel):
    """
    The prior on each challenger's log lift: a normal one, or a zero-centred scale mixture of
    normals (``scales`` and ``weights``, from ``estimate_lift_prior``). For a mixture,
    ``mean_log_lift`` is 0 and ``std_log_lift`` is the mixture's standard deviation.
    """

    mean_log_lift: float
    std_log_lift: float
    scales: Optional[List[float]] = Field(
        default=None, description="Standard deviations of the mixture's components; None: normal."
    )
    weights: Optional[List[float]] = Field(
        default=None, description="Weights of the mixture's components; None: normal."
    )

    @model_validator(mode="before")
    @classmethod
    def _from_mixture(cls, data: Any) -> Any:
        """Accepts a MixtureLiftPrior's fields (scales, weights) without mean and sd."""
        if isinstance(data, dict) and data.get("scales") is not None and "std_log_lift" not in data:
            scales = [float(v) for v in data["scales"]]
            weights = [float(v) for v in data.get("weights") or []]
            if len(weights) != len(scales):
                raise ValueError("scales and weights must have the same length.")
            data = {
                "mean_log_lift": 0.0,
                "std_log_lift": sum(w * v * v for v, w in zip(scales, weights)) ** 0.5,
                "scales": scales,
                "weights": weights,
            }
        return data


class MeanPriorSettings(FoeModel):
    """
    The Normal-Inverse-chi^2 prior of every arm's mean and variance on the route's scale (the
    values, or the logs of the positive values): mu | sigma^2 ~ N(mu0, sigma^2 / kappa0),
    sigma^2 ~ Inv-chi^2(nu0, sigma0_sq).
    """

    mu0: float
    kappa0: float
    nu0: float
    sigma0_sq: float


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
    metric_correction: Optional[Correction] = Field(
        default=None,
        description=(
            "Correction across the secondary metrics (holm, benjamini_hochberg, "
            "benjamini_yekutieli, e_bh or none); None without secondary metrics."
        ),
    )
    metric_gate: Optional[MetricGate] = Field(
        default=None,
        description=(
            "How the secondary metrics depend on the primary: serial (tested only when every "
            "challenger's primary test rejects) or none; None without secondary metrics."
        ),
    )
    guardrail_alpha: Optional[float] = Field(
        default=None,
        description="One-sided level of the guardrail outcomes; None without guardrails.",
    )
    rope: Optional[RopeSettings] = Field(
        default=None,
        description="The primary metric's region of practical equivalence; None without one.",
    )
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
    mean_prior: Optional[MeanPriorSettings] = Field(
        default=None,
        description=(
            "Bayesian model of means: the arms' Normal-Inverse-chi^2 prior; None there is the "
            "reference prior p(mu, sigma^2) proportional to 1 / sigma^2."
        ),
    )
    route: Optional[MeanRoute] = Field(
        default=None,
        description=(
            "Means: the model or test used. normal: the values (Bayesian), Welch's test (fixed). "
            "lognormal: a share of positive values with lognormal sizes."
        ),
    )
    n_samples: Optional[int] = Field(default=None, description="Monte Carlo draws.")
    seed: Optional[int] = Field(
        default=None,
        description="Seed that reproduces this call when passed back as seed=.",
    )
    learner: Optional[str] = Field(
        default=None,
        description=(
            "Cross-fitted adjustment: the prediction model, boosting or ridge for FOE's own and "
            "the class name for the caller's."
        ),
    )
    folds: Optional[int] = Field(
        default=None, description="Cross-fitted adjustment: folds of each random split."
    )
    repeats: Optional[int] = Field(
        default=None,
        description="Cross-fitted adjustment: random splits whose predictions were averaged.",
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
    unit_col: Optional[str] = Field(
        default=None, description="Column with the randomisation unit's id, as given."
    )
    count_max_unique: Optional[int] = None
    count_max_unique_ratio: Optional[float] = None
    zero_inflation_threshold: Optional[float] = None
    tau: Optional[float] = Field(
        default=None, description="Mixing variance of the mixture sequential test (MDE²)."
    )
    mde: Optional[float] = Field(
        default=None,
        description=(
            "Minimum detectable effect of a sequential test of a mean or ratio metric, an "
            "absolute difference in the metric's unit; tau = mde²."
        ),
    )
    metric_kind: Optional[MetricKind] = Field(
        default=None,
        description=(
            "What a test of sums compared: a mean per unit, a ratio, or a mean "
            "adjusted for a pre-period covariate."
        ),
    )
    type_ii_error: Optional[float] = Field(
        default=None, description="Type II error that sets the sequential futility boundary."
    )
    max_visitors: Optional[int] = Field(
        default=None,
        description=(
            "Planned visitors (units, for a mean or ratio metric): the cap, or the "
            "group-sequential horizon."
        ),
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
    "MeanPriorSettings",
]
