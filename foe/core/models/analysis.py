"""
The ``analyze()`` facade's options and result (roadmap item A4b; design note
docs/dev/design/analyze-facade.md, section 4).

One options model per method, and ``AnalysisResult``: the SRM check, one comparison per
challenger from the chosen method, the union of every part's risk flags and the settings echo.
"""

import dataclasses
import math
from typing import Any, Dict, List, Optional, Union, get_args, get_origin

import numpy as np
from pydantic import Field, field_validator, model_validator

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion
from foe.core.models.bayesian import BayesianResult
from foe.core.models.common import AlternativeHypothesis
from foe.core.models.flags import RiskFlags
from foe.core.models.frequentist import BoschlooResult, FrequentistResult
from foe.core.models.methods import AnalysisMethod
from foe.core.models.recommendation import Recommendation
from foe.core.models.sensitivity import Verdict
from foe.core.models.rows import SrmCheck
from foe.core.models.sequential_options import GSDSpendingMethod
from foe.core.models.settings import (
    AnalysisSettings,
    BetaPriorSettings,
    HistorySettings,
    LiftPriorSettings,
)
from foe.core.models.trajectory import GroupSequentialTrajectory, SequentialTrajectory


# --------------------------------------------------------------------- #
#  Options, one model per method
# --------------------------------------------------------------------- #

class FixedOptions(FoeModel):
    """Options of ``method="fixed"``: the score test of ``FrequentistEngine.run_synthesis``."""

    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED
    reduction_factor: float = Field(
        default=1.0,
        gt=0.0,
        description="Variance factor φ (see ExperimentInput.reduction_factor).",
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
    Options of ``method="bayesian"`` (``BayesianEngine.run_probability_analysis``).
    The priors take the settings models or the engine's ``BetaPrior``, ``LiftPrior`` and
    ``History``.
    """

    beta_prior: Optional[BetaPriorSettings] = Field(
        default=None, description="Beta prior of every arm's rate; None: Beta(1, 1)."
    )
    lift_prior: Optional[LiftPriorSettings] = Field(
        default=None, description="Normal prior on each challenger's log lift; None: N(0, 1)."
    )
    history: Optional[HistorySettings] = Field(
        default=None,
        description="History of the metric, split between the arms by visitors; None: none.",
    )
    n_samples: int = Field(default=100_000, gt=0, description="Monte Carlo draws.")
    seed: Optional[int] = Field(
        default=None, description="Seed of the draws; None: drawn, and echoed in the result."
    )

    @field_validator("beta_prior", "lift_prior", "history", mode="before")
    @classmethod
    def _accept_dataclasses(cls, value: Any) -> Any:
        return _as_dict(value)


class SequentialOptions(FoeModel):
    """Options of ``method="sequential"``: the mixture sequential test (``SequentialEngine``)."""

    tau: float = Field(
        ..., gt=0.0, description="Mixing variance, tau = MDE² (MDE as an absolute difference)."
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


# --------------------------------------------------------------------- #
#  Result
# --------------------------------------------------------------------- #

class ArmSummary(FoeModel):
    """One arm's counts, as analysed."""

    label: str
    visitors: int
    conversions: int
    rate: float = Field(..., description="conversions / visitors.")


Comparison = Union[
    FrequentistResult,
    BoschlooResult,
    BayesianResult,
    SequentialTrajectory,
    GroupSequentialTrajectory,
]

RESULT_FOR = {
    AnalysisMethod.FIXED: FrequentistResult,
    AnalysisMethod.EXACT: BoschlooResult,
    AnalysisMethod.BAYESIAN: BayesianResult,
    AnalysisMethod.SEQUENTIAL: SequentialTrajectory,
    AnalysisMethod.GROUP_SEQUENTIAL: GroupSequentialTrajectory,
}


class SensitivityCheck(FoeModel):
    """
    One method run next to the primary on the same data (roadmap item C1.1). Its comparisons
    are as its engine returns them; its verdicts are judged at the primary's one-tail level.
    It never changes the primary's comparisons or recommendation.
    """

    method: AnalysisMethod
    comparisons: List[Comparison] = Field(
        ..., min_length=1, description="One per challenger, in arm order."
    )
    verdicts: List[Verdict] = Field(..., min_length=1, description="One per challenger.")
    agrees: bool = Field(..., description="Every verdict agrees with the primary's.")
    analysis_settings: AnalysisSettings = Field(
        ..., description="The sensitivity method's own settings echo."
    )

    @model_validator(mode="after")
    def _check_comparisons(self) -> "SensitivityCheck":
        target = RESULT_FOR[self.method]
        wrong = [type(c).__name__ for c in self.comparisons if not isinstance(c, target)]
        if wrong:
            raise ValueError(f"method {self.method.value!r} returns {target.__name__}, got {wrong}.")
        if len(self.verdicts) != len(self.comparisons):
            raise ValueError("verdicts must have one entry per comparison.")
        return self


class AnalysisResult(FoeModel):
    """
    Result of ``analyze()``: the SRM check and one comparison per challenger from ``method``.

    ``risk_flags`` is the union of the SRM check's and every comparison's flags; a gating flag
    (``srm_detected``) means the comparisons should not be read until the mismatch is
    explained. ``sensitivity`` holds the other methods run on request (C1.1); they never
    change the primary, and ``methods_disagree`` is added when a verdict differs.
    ``guardrails`` and ``secondary`` stay empty until roadmap item B3.
    ``recommendation`` is None unless asked for (``analyze(recommend=True)`` or
    ``foe.analysis.recommend``).
    """

    method: AnalysisMethod
    arms: List[ArmSummary] = Field(..., min_length=2, description="Control first.")
    srm: SrmCheck
    comparisons: List[Comparison] = Field(
        ...,
        min_length=1,
        description=(
            "One per challenger, in arm order: FrequentistResult (fixed), BoschlooResult "
            "(exact), BayesianResult (bayesian), SequentialTrajectory (sequential) or "
            "GroupSequentialTrajectory (group_sequential)."
        ),
    )
    sensitivity: List[SensitivityCheck] = Field(
        default_factory=list,
        description=(
            "Other methods run on the same data on request (analyze(sensitivity=[...])); "
            "they never change the primary. methods_disagree when a verdict differs."
        ),
    )
    guardrails: List[Any] = Field(default_factory=list, description="Always empty until B3.")
    secondary: List[Any] = Field(default_factory=list, description="Always empty until B3.")
    recommendation: Optional[Recommendation] = Field(
        default=None,
        description="The action the result supports; None unless asked for (recommend=True).",
    )
    risk_flags: RiskFlags
    analysis_settings: AnalysisSettings = Field(
        ...,
        description=(
            "The method's settings echo, with srm_alpha and expected_ratio of the SRM check."
        ),
    )
    schema_version: SchemaVersion = Field(
        default=SCHEMA_VERSION, description="Result contract version; see docs/stability.md."
    )

    @model_validator(mode="after")
    def _check_comparisons(self) -> "AnalysisResult":
        target = RESULT_FOR[self.method]
        wrong = [type(c).__name__ for c in self.comparisons if not isinstance(c, target)]
        if wrong:
            raise ValueError(f"method {self.method.value!r} returns {target.__name__}, got {wrong}.")
        if len(self.comparisons) != len(self.arms) - 1:
            raise ValueError("comparisons must have one entry per challenger.")
        return self

    def to_arrays(self) -> Dict[str, np.ndarray]:
        """
        One float array per numeric comparison field, one entry per challenger in arm order;
        for trajectories the fields of the final look. An interval field ``x`` becomes
        ``x_lower`` and ``x_upper``; None becomes NaN; booleans become 0.0 / 1.0. Text, enum
        and list fields are left out.
        """
        rows = [_comparison_row(c) for c in self.comparisons]
        model = type(rows[0])
        out: Dict[str, np.ndarray] = {}
        for name, field in model.model_fields.items():
            kind = _field_kind(field.annotation)
            values = [getattr(row, name) for row in rows]
            if kind == "number":
                out[name] = np.array(
                    [math.nan if v is None else float(v) for v in values], dtype=float
                )
            elif kind == "interval":
                for i, end in enumerate(("lower", "upper")):
                    out[f"{name}_{end}"] = np.array(
                        [math.nan if v is None else float(v[i]) for v in values], dtype=float
                    )
        return out


def _comparison_row(comparison: Comparison) -> FoeModel:
    if isinstance(comparison, (SequentialTrajectory, GroupSequentialTrajectory)):
        return comparison.final
    return comparison


def _field_kind(annotation: Any) -> Optional[str]:
    """'number' for int / float / bool (optional or not), 'interval' for a pair of
    floats, None otherwise."""
    if get_origin(annotation) is Union:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) != 1:
            return None
        annotation = args[0]
    if annotation in (int, float, bool):
        return "number"
    if get_origin(annotation) is tuple and get_args(annotation) == (float, float):
        return "interval"
    return None


__all__ = [
    "AnalysisMethod",
    "AnalysisResult",
    "ArmSummary",
    "BayesianOptions",
    "ExactOptions",
    "FixedOptions",
    "GroupSequentialOptions",
    "MethodOptions",
    "SequentialOptions",
]
