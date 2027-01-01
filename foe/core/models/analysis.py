"""
The ``analyze()`` facade's options and result (roadmap item A4b; design note
docs/dev/design/analyze-facade.md, section 4).

One options model per method, and ``AnalysisResult``: the SRM check, one comparison per
challenger from the chosen method, the union of every part's risk flags and the settings echo.
"""

import math
from typing import Any, Dict, List, Optional, Union, get_args, get_origin

import numpy as np
from pydantic import Field, model_validator

from foe.core.models.base import SCHEMA_VERSION, FoeModel, SchemaVersion
from foe.core.models.bayesian import BayesianResult
from foe.core.models.flags import RiskFlags
from foe.core.models.frequentist import BoschlooResult, FrequentistResult
from foe.core.models.means import MeanTestResult
from foe.core.models.methods import AnalysisMethod
from foe.core.models.exposure import ComplierEffect
from foe.core.models.trigger import DilutedEffect
from foe.core.models.metrics import GuardrailMetric, RopeCheck, SecondaryMetric
from foe.core.models.options import (
    BayesianOptions,
    ExactOptions,
    FixedOptions,
    GroupSequentialOptions,
    MethodOptions,
    SequentialOptions,
)
from foe.core.models.plan import PlanCheck
from foe.core.models.recommendation import Recommendation
from foe.core.models.sensitivity import Verdict
from foe.core.models.rows import SrmCheck
from foe.core.models.sequential_options import MetricKind
from foe.core.models.settings import AnalysisSettings
from foe.core.models.trajectory import (
    GroupSequentialMeanTrajectory,
    GroupSequentialTrajectory,
    SequentialMeanTrajectory,
    SequentialTrajectory,
)


# --------------------------------------------------------------------- #
#  Result
# --------------------------------------------------------------------- #

class ArmSummary(FoeModel):
    """One arm's counts, as analysed."""

    label: str
    visitors: int
    conversions: int = Field(
        ..., description="Converted visitors; for a mean, visitors with a positive total."
    )
    rate: float = Field(
        ...,
        description="conversions / visitors, also when the primary is a mean (then not the primary).",
    )
    total: Optional[float] = Field(
        default=None, description="Sum of the visitors' totals; None for a conversion primary."
    )
    mean: Optional[float] = Field(
        default=None,
        description=(
            "total / visitors, the sample mean; None for a conversion primary. On the lognormal "
            "route the comparison's estimates are the model's and differ from it."
        ),
    )


Comparison = Union[
    FrequentistResult,
    BoschlooResult,
    BayesianResult,
    SequentialTrajectory,
    GroupSequentialTrajectory,
    MeanTestResult,
    SequentialMeanTrajectory,
    GroupSequentialMeanTrajectory,
]

RESULT_FOR = {
    AnalysisMethod.FIXED: FrequentistResult,
    AnalysisMethod.EXACT: BoschlooResult,
    AnalysisMethod.BAYESIAN: BayesianResult,
    AnalysisMethod.SEQUENTIAL: SequentialTrajectory,
    AnalysisMethod.GROUP_SEQUENTIAL: GroupSequentialTrajectory,
}

# The same for a mean per visitor; the exact method has no test of means.
MEAN_RESULT_FOR = {
    AnalysisMethod.FIXED: MeanTestResult,
    AnalysisMethod.BAYESIAN: BayesianResult,
    AnalysisMethod.SEQUENTIAL: SequentialMeanTrajectory,
    AnalysisMethod.GROUP_SEQUENTIAL: GroupSequentialMeanTrajectory,
}


def _wrong_types(method: AnalysisMethod, comparisons: list, allowed: tuple) -> None:
    wrong = [type(c).__name__ for c in comparisons if not isinstance(c, allowed)]
    if wrong or len({type(c) for c in comparisons}) > 1:
        names = " or ".join(t.__name__ for t in allowed)
        raise ValueError(f"method {method.value!r} returns {names}, got "
                         f"{wrong or [type(c).__name__ for c in comparisons]}.")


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
    verdicts: List[Verdict] = Field(..., min_length=1,
                                    description="One per challenger.")
    agrees: bool = Field(..., description="Every verdict agrees with the primary's.")
    analysis_settings: AnalysisSettings = Field(
        ..., description="The sensitivity method's own settings echo."
    )

    @model_validator(mode="after")
    def _check_comparisons(self) -> "SensitivityCheck":
        allowed = (RESULT_FOR[self.method],)
        if self.method == AnalysisMethod.FIXED:
            allowed += (MeanTestResult,)
        _wrong_types(self.method, self.comparisons, allowed)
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
    ``secondary`` and ``guardrails`` hold the other metrics given to ``analyze()`` (B3): the
    secondaries with p-values corrected across them, the guardrails with their outcomes.
    ``recommendation`` is None unless asked for (``analyze(recommend=True)`` or
    ``foe.analysis.recommend``). ``plan_check`` compares the call with its analysis plan
    (C1.2) and is None without one.
    """

    method: AnalysisMethod
    metric_kind: Optional[MetricKind] = Field(
        default=None,
        description=(
            "mean: the primary is a mean per visitor (analyze(values=...)); None: a conversion "
            "rate."
        ),
    )
    arms: List[ArmSummary] = Field(..., min_length=2, description="Control first.")
    srm: SrmCheck
    comparisons: List[Comparison] = Field(
        ...,
        min_length=1,
        description=(
            "One per challenger, in arm order: FrequentistResult (fixed), MeanTestResult (fixed, "
            "for a mean per visitor), BoschlooResult "
            "(exact), BayesianResult (bayesian), SequentialTrajectory (sequential) or "
            "GroupSequentialTrajectory (group_sequential); for a mean per visitor the last two "
            "are SequentialMeanTrajectory and GroupSequentialMeanTrajectory."
        ),
    )
    sensitivity: List[SensitivityCheck] = Field(
        default_factory=list,
        description=(
            "Other methods run on the same data on request (analyze(sensitivity=[...])); "
            "they never change the primary. methods_disagree when a verdict differs."
        ),
    )
    guardrails: List[GuardrailMetric] = Field(
        default_factory=list,
        description="One per guardrail metric (analyze(guardrails=...)), in the order given.",
    )
    secondary: List[SecondaryMetric] = Field(
        default_factory=list,
        description="One per secondary metric (analyze(secondary=...)), in the order given.",
    )
    rope: Optional[RopeCheck] = Field(
        default=None,
        description=(
            "The primary metric against its region of practical equivalence "
            "(analyze(rope=...) or the plan's); None without one."
        ),
    )
    complier_effect: Optional[ComplierEffect] = Field(
        default=None,
        description=(
            "The effect on the users who received the change, per challenger "
            "(analyze(exposure=...)); None without exposure counts."
        ),
    )
    dilution: Optional[DilutedEffect] = Field(
        default=None,
        description=(
            "For an analysis of triggered users: the site-wide effect per challenger, the "
            "trigger-imbalance check and the untriggered users' test (analyze(dilution=...)); "
            "None otherwise."
        ),
    )
    recommendation: Optional[Recommendation] = Field(
        default=None,
        description="The action the result supports; None unless asked for (recommend=True).",
    )
    plan_check: Optional[PlanCheck] = Field(
        default=None,
        description=(
            "The analysis checked against its plan (analyze(plan=...)); None without a plan."
        ),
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
        results = MEAN_RESULT_FOR if self.metric_kind == MetricKind.MEAN else RESULT_FOR
        if self.method not in results:
            raise ValueError(
                f"method {self.method.value!r} has no test of a mean per visitor.")
        target = results[self.method]
        _wrong_types(self.method, self.comparisons, (target,))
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
    if isinstance(comparison, (SequentialTrajectory, GroupSequentialTrajectory,
                               SequentialMeanTrajectory, GroupSequentialMeanTrajectory)):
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
