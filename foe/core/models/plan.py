"""
The analysis plan (roadmap item C1.2; design note docs/dev/design/analysis-plan.md).

An ``AnalysisPlan`` holds the choices ``analyze()`` makes, written before the data: the primary
metric, the variants and their split, the method with its alpha and options, the sensitivity
methods and, for a fixed-horizon method, the planned visitors. ``plan_hash()`` fingerprints it,
so the caller can record the hash where its date is on record. ``analyze(plan=...)`` takes its
choices from the plan and reports every difference in a ``PlanCheck``.

The plan holds only what ``analyze()`` can check (note decision 1). ``mde``, ``power``,
``experiment_id`` and ``notes`` are recorded for people; ``mde`` is checked against tau for the
mixture sequential test.
"""

import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import Field, field_validator, model_validator

from foe.core.models.base import FoeModel
from foe.core.models.flags import RiskFlag
from foe.core.models.methods import DEFAULT_ALPHA, FIXED_HORIZON, AnalysisMethod
from foe.core.models.metrics import MetricGate, MetricRole, MetricSpec, RopeSettings
from foe.core.models.settings import Correction
from foe.core.models.options import OPTIONS_FOR, MethodOptions, SequentialOptions
from foe.core.models.sequential_options import MetricKind

_METHOD_OF = {cls: method for method, cls in OPTIONS_FOR.items()}


def _method_options(method: AnalysisMethod, value: Any) -> Any:
    """``value`` as the options model of ``method``: defaults for None, a dict validated by
    that method's model, a model of another method refused."""
    cls = OPTIONS_FOR[method]
    if value is None:
        required = [n for n, f in cls.model_fields.items() if f.is_required()]
        if required:
            raise ValueError(
                f"method {method.value!r} needs options ({cls.__name__}) with "
                f"{', '.join(required)}."
            )
        return cls()
    if isinstance(value, dict):
        return cls.model_validate(value)
    if not isinstance(value, cls):
        raise ValueError(
            f"method {method.value!r} takes {cls.__name__}, got {type(value).__name__}."
        )
    return value


class PlannedCheck(FoeModel):
    """One sensitivity method of a plan, with its options (defaults filled in)."""

    method: AnalysisMethod
    options: MethodOptions

    @model_validator(mode="before")
    @classmethod
    def _options_of_method(cls, data: Any) -> Any:
        if isinstance(data, dict) and "method" in data:
            method = AnalysisMethod(data["method"])
            if method not in FIXED_HORIZON:
                raise ValueError(f"{method.value!r} cannot be a sensitivity check.")
            data = {**data, "method": method,
                    "options": _method_options(method, data.get("options"))}
        return data


class AnalysisPlan(FoeModel):
    """
    The choices of one experiment's analysis, written before the data (roadmap item C1.2).

    Validated when built: the options belong to the method (None: its defaults, filled in),
    alpha is refused for the Bayesian method (None: 0.05 for the others, filled in), the
    sensitivity methods follow ``analyze()``'s rules, ``expected_split`` has one weight per
    variant, ``planned_visitors`` is given for the fixed-horizon methods and refused for the
    sequential ones (their horizon is in their options), and with the mixture sequential test a
    given ``mde`` satisfies tau = mde².
    """

    experiment_id: Optional[str] = Field(
        default=None, description="The caller's identifier of the experiment; recorded, hashed."
    )
    primary_metric: str = Field(
        ..., min_length=1, description="The metric analyze() decides on (analyze(metric=...))."
    )
    metric_kind: Optional[MetricKind] = Field(
        default=None,
        description=(
            "mean: the primary is a mean per visitor (analyze(values=...)); None: a conversion "
            "rate."
        ),
    )
    variants: List[str] = Field(..., min_length=2,
                                description="Variant labels, control first.")
    expected_split: Optional[List[float]] = Field(
        default=None, description="Planned traffic weights per variant; None: equal."
    )
    method: AnalysisMethod = Field(..., description="The primary method.")
    alpha: Optional[float] = Field(
        default=None,
        description="Significance level before correction; None for the Bayesian method.",
    )
    options: Optional[MethodOptions] = Field(
        default=None, description="The method's options model, defaults filled in."
    )
    sensitivity: List[PlannedCheck] = Field(
        default_factory=list, description="Sensitivity methods (C1.1), in order."
    )
    planned_visitors: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "Visitors of all arms together at the planned analysis; fixed-horizon methods "
            "only (fixed, exact, bayesian)."
        ),
    )
    mde: Optional[float] = Field(
        default=None,
        gt=0.0,
        description=(
            "Minimum detectable effect, an absolute difference in rate, or in the metric's unit "
            "for a mean; recorded (checked "
            "against tau = mde² for the sequential method)."
        ),
    )
    power: Optional[float] = Field(
        default=None, gt=0.0, lt=1.0, description="Planned power at the MDE; recorded."
    )
    notes: Optional[str] = Field(
        default=None, description="Free text; recorded, hashed.")
    metrics: List[MetricSpec] = Field(
        default_factory=list,
        description=(
            "Secondary and guardrail metrics (B3), with direction and, for a guardrail, its "
            "margin; the primary is primary_metric."
        ),
    )
    metric_correction: Optional[Correction] = Field(
        default=None,
        description="Correction across the secondary metrics; None: holm.",
    )
    metric_gate: Optional[MetricGate] = Field(
        default=None,
        description=(
            "Gate from the primary to the secondary metrics (C2.2): serial or none; None: "
            "serial, or none with a Bayesian primary."
        ),
    )
    rope: Optional[RopeSettings] = Field(
        default=None,
        description="The primary metric's region of practical equivalence (B4); None: none.",
    )
    exposure: Optional[bool] = Field(
        default=None,
        description=(
            "True when the effect on the exposed users (C2.4) is part of the analysis; an "
            "analyze(exposure=...) the plan does not declare adds options_changed. None: not."
        ),
    )
    trigger: Optional[bool] = Field(
        default=None,
        description=(
            "True when the analysis is of triggered users with a site-wide translation (C2.5); "
            "an analyze(dilution=...) the plan does not declare adds options_changed. None: not."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _fill(cls, data: Any) -> Any:
        """Fills the options and alpha with their defaults and turns the sensitivity methods
        (names, options models or PlannedCheck dicts) into PlannedChecks."""
        if not isinstance(data, dict) or "method" not in data:
            return data
        data = dict(data)
        method = AnalysisMethod(data["method"])
        data["method"] = method
        data["options"] = _method_options(method, data.get("options"))
        if method != AnalysisMethod.BAYESIAN and data.get("alpha") is None:
            data["alpha"] = DEFAULT_ALPHA
        items = data.get("sensitivity") or []
        if isinstance(items, (str, AnalysisMethod)) or not isinstance(items, (list, tuple)):
            raise ValueError(
                "sensitivity takes a list of method names or options models.")
        checks = []
        for item in items:
            if isinstance(item, (str, AnalysisMethod)):
                checks.append({"method": AnalysisMethod(item)})
            elif type(item) in _METHOD_OF:
                checks.append({"method": _METHOD_OF[type(item)], "options": item})
            else:
                checks.append(item)
        data["sensitivity"] = checks
        return data

    @field_validator("variants")
    @classmethod
    def _labels(cls, labels: List[str]) -> List[str]:
        if not all(labels):
            raise ValueError("variants must be non-empty strings.")
        if len(set(labels)) != len(labels):
            raise ValueError(f"variants must be unique; got {labels}.")
        return labels

    @model_validator(mode="after")
    def _check(self) -> "AnalysisPlan":
        method = self.method
        if method == AnalysisMethod.BAYESIAN:
            if self.alpha is not None:
                raise ValueError(
                    "The Bayesian method has no significance level; leave alpha None.")
        elif not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be between 0 and 1; got {self.alpha}.")
        if self.expected_split is not None:
            if len(self.expected_split) != len(self.variants):
                raise ValueError(
                    f"expected_split has {len(self.expected_split)} weights for "
                    f"{len(self.variants)} variants."
                )
            if not all(w > 0 for w in self.expected_split):
                raise ValueError("expected_split weights must be positive.")
        seen = []
        for check in self.sensitivity:
            if method not in FIXED_HORIZON:
                raise ValueError(
                    f"method {method.value!r} takes no sensitivity checks.")
            if check.method not in FIXED_HORIZON:
                raise ValueError(
                    f"{check.method.value!r} cannot be a sensitivity check.")
            if check.method == method:
                raise ValueError(f"{check.method.value!r} is the primary method.")
            if check.method in seen:
                raise ValueError(
                    f"{check.method.value!r} appears twice in sensitivity.")
            seen.append(check.method)
        if method in FIXED_HORIZON:
            if self.planned_visitors is None:
                raise ValueError(
                    f"method {method.value!r} needs planned_visitors: the visitors of all "
                    "arms together at the planned analysis."
                )
        elif self.planned_visitors is not None:
            raise ValueError(
                f"method {method.value!r} takes no planned_visitors; its horizon is "
                "max_visitors in its options."
            )
        check_metric_kind(
            self.metric_kind, [(method, self.options)] +
            [(c.method, c.options) for c in self.sensitivity],
        )
        if self.metric_kind is not None and (self.exposure or self.trigger):
            raise ValueError("exposure and trigger are for a conversion primary.")
        _check_metrics(self.primary_metric, self.metrics, self.metric_correction)
        if (
            isinstance(self.options, SequentialOptions)
            and self.mde is not None
            and not math.isclose(self.options.tau, self.mde ** 2, rel_tol=1e-9)
        ):
            raise ValueError(
                f"tau ({self.options.tau}) must equal mde² ({self.mde ** 2}) for the "
                "sequential method."
            )
        return self

    def canonical(self) -> Dict[str, Any]:
        """The plan as hashed: JSON values, None and empty lists left out, and the Bayesian
        ``seed`` left out (note section 4)."""
        return _prune(self.model_dump(mode="json"))

    def plan_hash(self) -> str:
        """SHA-256 of the canonical JSON (keys sorted, no whitespace, UTF-8), as 64 lowercase
        hex digits. Equal plans get equal hashes; a field added in a later release keeps old
        plans' hashes; a changed default changes it."""
        text = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


METRIC_CORRECTIONS = (
    Correction.HOLM,
    Correction.BENJAMINI_HOCHBERG,
    Correction.BENJAMINI_YEKUTIELI,
    Correction.E_BH,
    Correction.NONE,
)


_MEAN_METHODS = (AnalysisMethod.FIXED, AnalysisMethod.BAYESIAN, AnalysisMethod.SEQUENTIAL,
                 AnalysisMethod.GROUP_SEQUENTIAL)


def check_metric_kind(
    kind: Optional[MetricKind], methods: Sequence[Tuple[AnalysisMethod, MethodOptions]]
) -> None:
    """Refuses methods and options that do not apply to the primary's kind: for a mean per visitor
    the exact method and the options of rates, for a rate a mean's ``route``."""
    if kind not in (None, MetricKind.MEAN):
        raise ValueError(
            f"metric_kind {kind.value!r} cannot be the primary; use 'mean' or None.")
    for method, options in methods:
        if kind is None:
            if getattr(options, "route", None) is not None:
                raise ValueError(
                    "route is for a mean per visitor (analyze(values=...)).")
            continue
        if method not in _MEAN_METHODS:
            raise ValueError(
                f"method {method.value!r} does not take a mean per visitor; use "
                + ", ".join(m.value for m in _MEAN_METHODS) + "."
            )
        if getattr(options, "reduction_factor", 1.0) != 1.0:
            raise ValueError("reduction_factor does not apply to a mean per visitor.")
        if getattr(options, "history", None) is not None:
            raise ValueError(
                "history is of a conversion rate; it does not apply to a mean.")


def _check_metrics(
    primary: Optional[str], metrics: List[MetricSpec], correction: Optional[Correction]
) -> None:
    """Secondary and guardrail specs only, each name once and not the primary's; a correction
    across metrics that FOE offers."""
    names = [m.name for m in metrics]
    if len(set(names)) != len(names):
        raise ValueError(f"metric names must be unique; got {names}.")
    for spec in metrics:
        if spec.role == MetricRole.PRIMARY:
            raise ValueError(
                f"metric {spec.name!r}: the primary metric is primary_metric, not in metrics."
            )
        if primary is not None and spec.name == primary:
            raise ValueError(f"metric {spec.name!r} is the primary metric.")
    if correction is not None and correction not in METRIC_CORRECTIONS:
        raise ValueError(
            f"metric_correction {correction.value!r} is not a correction across metrics; use "
            + ", ".join(c.value for c in METRIC_CORRECTIONS) + "."
        )


def options_dump(options: Any) -> Dict[str, Any]:
    """An options model as compared and hashed: JSON values, without the Bayesian seed."""
    return _prune(options.model_dump(mode="json"))


def _prune(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key == "seed":
                continue
            item = _prune(item)
            if item is None or item == [] or item == {}:
                continue
            out[key] = item
        return out
    if isinstance(value, list):
        return [_prune(v) for v in value]
    return value


class PlanDeviation(FoeModel):
    """One difference between an analysis and its plan."""

    field: str = Field(
        ..., description='The plan field: "alpha", "options.alternative", "planned_visitors", ...'
    )
    planned: Any = Field(default=None, description="The plan's value, as JSON.")
    used: Any = Field(default=None, description="The analysis's value, as JSON.")
    flag: Optional[RiskFlag] = Field(
        default=None, description="The flag it raises; None for a difference only recorded."
    )


class PlanCheck(FoeModel):
    """An analysis checked against its plan (``analyze(plan=...)``)."""

    plan: AnalysisPlan = Field(..., description="The plan, defaults filled in.")
    plan_hash: str = Field(
        ..., pattern=r"^[0-9a-f]{64}$", description="plan.plan_hash(); also in analysis_settings."
    )
    deviations: List[PlanDeviation] = Field(
        default_factory=list, description="Empty when the analysis follows the plan."
    )
    follows_plan: bool = Field(..., description="deviations is empty.")

    @model_validator(mode="after")
    def _consistent(self) -> "PlanCheck":
        if self.follows_plan != (not self.deviations):
            raise ValueError(
                "follows_plan must be true exactly when deviations is empty.")
        return self


__all__ = ["METRIC_CORRECTIONS", "AnalysisPlan", "PlanCheck", "PlanDeviation", "PlannedCheck",
           "check_metric_kind"]
