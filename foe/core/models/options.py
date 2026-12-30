"""
The options of ``analyze()``: one model per method (roadmap item A4b; design note
docs/dev/design/analyze-facade.md, section 4). In their own module so that the analysis plan
(``foe.core.models.plan``) can use them without an import cycle.
"""

import dataclasses
from typing import Any, Optional, Union

from pydantic import Field, field_validator

from foe.core.models.base import FoeModel
from foe.core.models.bayesian_options import MeanRoute
from foe.core.models.common import AlternativeHypothesis
from foe.core.models.methods import AnalysisMethod
from foe.core.models.sequential_options import GSDSpendingMethod
from foe.core.models.settings import BetaPriorSettings, HistorySettings, LiftPriorSettings


# --------------------------------------------------------------------- #
#  Options, one model per method
# --------------------------------------------------------------------- #

class FixedOptions(FoeModel):
    """
    Options of ``method="fixed"``: the score test of ``FrequentistEngine.run_synthesis``, or for a
    mean per visitor ``ContinuousMetricEngine.mean_test_from_sums``.
    """

    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED
    reduction_factor: float = Field(
        default=1.0,
        gt=0.0,
        description="Variance factor φ (see ExperimentInput.reduction_factor); rates only.",
    )
    route: Optional[MeanRoute] = Field(
        default=None,
        description=(
            "A mean per visitor only. normal: Welch's test; lognormal: the lognormal test of "
            "means; None: the lognormal test when every arm passes the lognormality check, "
            "Welch's otherwise."
        ),
    )


class ExactOptions(FoeModel):
    """Options of ``method="exact"``: Boschloo's exact test (``BoschlooEngine``)."""

    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED
    max_visitors_per_arm: int = Field(
        default=1000,
        gt=0,
        description="Refuse inputs with more visitors in an arm (runtime grows steeply).",
    )
    sampling_points: int = Field(
        default=32, gt=0, description="Nuisance-parameter grid points of the exact test."
    )


def _as_dict(value: Any) -> Any:
    """Accepts the engine's prior dataclasses (BetaPrior, LiftPrior, History) as well."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    return value


class BayesianOptions(FoeModel):
    """
    Options of ``method="bayesian"`` (``BayesianEngine.run_probability_analysis``, or for a mean
    per visitor ``run_mean_analysis_from_sums``).
    The priors take the settings models or the engine's ``BetaPrior``, ``LiftPrior`` and
    ``History``.
    """

    beta_prior: Optional[BetaPriorSettings] = Field(
        default=None, description="Beta prior of every arm's rate (a mean: of its share of visitors with a "
        "positive total); None: Beta(1, 1)."
    )
    lift_prior: Optional[LiftPriorSettings] = Field(
        default=None, description="Normal prior on each challenger's log lift; None: N(0, 1)."
    )
    history: Optional[HistorySettings] = Field(
        default=None,
        description="History of the metric, split between the arms by visitors; None: none. "
        "Rates only.",
    )
    n_samples: int = Field(default=100_000, gt=0, description="Monte Carlo draws.")
    seed: Optional[int] = Field(
        default=None, description="Seed of the draws; None: drawn, and echoed in the result."
    )
    route: Optional[MeanRoute] = Field(
        default=None,
        description=(
            "A mean per visitor only. normal or lognormal: the model; None: lognormal when every "
            "arm passes the lognormality check, normal otherwise."
        ),
    )

    @field_validator("beta_prior", "lift_prior", "history", mode="before")
    @classmethod
    def _accept_dataclasses(cls, value: Any) -> Any:
        return _as_dict(value)


class SequentialOptions(FoeModel):
    """Options of ``method="sequential"``: the mixture sequential test (``SequentialEngine``)."""

    tau: float = Field(
        ..., gt=0.0, description="Mixing variance, tau = MDE² (MDE as an absolute difference, "
        "for a mean per visitor in its unit)."
    )
    type_ii_error: float = Field(
        default=0.2, gt=0.0, lt=1.0, description="Type II error of the futility boundary."
    )
    max_visitors: Optional[int] = Field(
        default=None, gt=0, description="Challenger visitors at which the test stops; None: no cap."
    )


class GroupSequentialOptions(FoeModel):
    """Options of ``method="group_sequential"`` (``GSDEngine``)."""

    max_visitors: int = Field(
        ..., gt=0, description="Planned visitors of challenger and control together (t = 1)."
    )
    spending_function: GSDSpendingMethod = GSDSpendingMethod.OBRIEN_FLEMING
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED


MethodOptions = Union[
    FixedOptions, ExactOptions, BayesianOptions, SequentialOptions, GroupSequentialOptions
]

OPTIONS_FOR = {
    AnalysisMethod.FIXED: FixedOptions,
    AnalysisMethod.EXACT: ExactOptions,
    AnalysisMethod.BAYESIAN: BayesianOptions,
    AnalysisMethod.SEQUENTIAL: SequentialOptions,
    AnalysisMethod.GROUP_SEQUENTIAL: GroupSequentialOptions,
}


__all__ = [
    "BayesianOptions",
    "ExactOptions",
    "FixedOptions",
    "GroupSequentialOptions",
    "MethodOptions",
    "OPTIONS_FOR",
    "SequentialOptions",
]
