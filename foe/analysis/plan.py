"""
An ``analyze()`` call checked against its analysis plan (roadmap item C1.2; design note
docs/dev/design/analysis-plan.md, sections 5 and 6).

``resolve`` fills the choices the call leaves out from the plan (note decision 2); ``check``
lists every difference between the call and the plan as a ``PlanDeviation`` with its flag:

- ``metric`` not the plan's primary metric: ``metric_added_post_hoc``;
- ``method``: ``method_changed``; ``alpha``: ``alpha_changed`` (compared when neither method is
  Bayesian, as the Bayesian method has none); an option of the same method, the Bayesian seed
  excepted: ``options_changed``, one deviation per option;
- ``variants`` or ``expected_split`` (compared as proportions): ``arms_changed``;
- fewer visitors than ``planned_visitors``: ``stopped_before_plan``, when the planned or the
  used method is fixed-horizon (C1.19: a sequential method chosen after the data is not a
  planned early stop); more visitors: recorded without a flag (decision 7);
- sensitivity methods added, dropped or with other options: recorded without a flag
  (decision 8).

Every flag is diagnostic (decision 6).
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

from foe.core.models import (
    AnalysisMethod,
    AnalysisPlan,
    PlanCheck,
    PlanDeviation,
    RiskFlag,
)
from foe.core.models.methods import DEFAULT_ALPHA, FIXED_HORIZON
from foe.core.models.options import OPTIONS_FOR, MethodOptions
from foe.core.models.plan import options_dump

_METHOD_OF = {cls: method for method, cls in OPTIONS_FOR.items()}


@dataclass(frozen=True)
class Resolved:
    """The choices of one call after the plan has filled in those it left out."""

    method: AnalysisMethod
    alpha: Optional[float]
    options: Optional[MethodOptions]
    expected_split: Optional[List[float]]
    sensitivity: Optional[List[Any]]
    metric: str


def as_plan(plan: Union[AnalysisPlan, Dict[str, Any]]) -> AnalysisPlan:
    """``plan`` as an ``AnalysisPlan``: a model as is, a dict validated."""
    if isinstance(plan, AnalysisPlan):
        return plan
    if isinstance(plan, dict):
        return AnalysisPlan.model_validate(plan)
    raise ValueError(
        f"plan takes an AnalysisPlan or a dict, got {type(plan).__name__}.")


def resolve(
    plan: AnalysisPlan,
    variants: Sequence[str],
    method: Union[AnalysisMethod, str, None],
    alpha: Optional[float],
    options: Any,
    expected_split: Optional[Sequence[float]],
    sensitivity: Optional[Sequence[Any]],
    metric: Optional[str],
) -> Resolved:
    """The call's choices, each from the call when given and from the plan otherwise.

    With another method than the plan's, the plan's options do not apply (the method's
    defaults are used), nor its alpha when either method is Bayesian, and only the plan's
    sensitivity methods that the new method allows are kept. The plan's ``expected_split``
    applies only to the plan's variants: with other variants the call must give its own.
    """
    used = AnalysisMethod(method) if method is not None else plan.method
    if options is None and used == plan.method:
        options = plan.options
    if alpha is None and used != AnalysisMethod.BAYESIAN and plan.method != AnalysisMethod.BAYESIAN:
        alpha = plan.alpha
    if expected_split is None and plan.expected_split is not None:
        if list(variants) != plan.variants:
            raise ValueError(
                "variants differ from the plan's, so its expected_split does not apply; "
                "give expected_split for these variants."
            )
        expected_split = plan.expected_split
    if sensitivity is None:
        sensitivity = [
            c.options for c in plan.sensitivity
            if used in FIXED_HORIZON and c.method != used
        ]
    return Resolved(
        method=used,
        alpha=alpha,
        options=options,
        expected_split=None if expected_split is None else list(expected_split),
        sensitivity=list(sensitivity),
        metric=metric if metric is not None else plan.primary_metric,
    )


def check(
    plan: AnalysisPlan,
    *,
    metric: str,
    method: AnalysisMethod,
    alpha: Optional[float],
    options: MethodOptions,
    variants: Sequence[str],
    expected_split: Optional[Sequence[float]],
    sensitivity: Sequence[MethodOptions],
    visitors: int,
) -> PlanCheck:
    """The call (its choices as used, ``visitors`` of all arms together) against ``plan``."""
    out: List[PlanDeviation] = []

    def add(field: str, planned: Any, used: Any, flag: Optional[RiskFlag]) -> None:
        out.append(PlanDeviation(field=field, planned=planned, used=used, flag=flag))

    if metric != plan.primary_metric:
        add("metric", plan.primary_metric, metric, RiskFlag.METRIC_ADDED_POST_HOC)
    if method != plan.method:
        add("method", plan.method.value, method.value, RiskFlag.METHOD_CHANGED)
    bayes = AnalysisMethod.BAYESIAN
    if method != bayes and plan.method != bayes:
        used_alpha = DEFAULT_ALPHA if alpha is None else alpha
        if not math.isclose(used_alpha, plan.alpha, rel_tol=1e-12):
            add("alpha", plan.alpha, used_alpha, RiskFlag.ALPHA_CHANGED)
    if method == plan.method:
        planned_opts, used_opts = options_dump(plan.options), options_dump(options)
        for name in sorted(set(planned_opts) | set(used_opts)):
            if planned_opts.get(name) != used_opts.get(name):
                add(f"options.{name}", planned_opts.get(name), used_opts.get(name),
                    RiskFlag.OPTIONS_CHANGED)
    if list(variants) != plan.variants:
        add("variants", plan.variants, list(variants), RiskFlag.ARMS_CHANGED)
    if _split_differs(plan.expected_split, expected_split):
        add("expected_split", plan.expected_split,
            None if expected_split is None else list(expected_split), RiskFlag.ARMS_CHANGED)
    # By the planned method too (C1.19): a fixed-horizon plan run with a sequential method at an
    # early stop is still before its planned sample.
    if plan.planned_visitors is not None and (
        method in FIXED_HORIZON or plan.method in FIXED_HORIZON
    ):
        if visitors < plan.planned_visitors:
            add("planned_visitors", plan.planned_visitors, visitors,
                RiskFlag.STOPPED_BEFORE_PLAN)
        elif visitors > plan.planned_visitors:
            add("planned_visitors", plan.planned_visitors, visitors, None)
    planned_checks = [_check_dump(c.method, c.options) for c in plan.sensitivity]
    used_checks = [_check_dump(_METHOD_OF[type(o)], o) for o in sensitivity]
    if planned_checks != used_checks:
        add("sensitivity", planned_checks, used_checks, None)

    return PlanCheck(
        plan=plan,
        plan_hash=plan.plan_hash(),
        deviations=out,
        follows_plan=not out,
    )


def _check_dump(method: AnalysisMethod, options: MethodOptions) -> Dict[str, Any]:
    dumped = {"method": method.value}
    opts = options_dump(options)
    if opts:
        dumped["options"] = opts
    return dumped


def _split_differs(planned: Optional[Sequence[float]], used: Optional[Sequence[float]]) -> bool:
    """Whether two splits differ as proportions; None (equal weights) on both sides is no
    difference whatever the number of arms."""
    if planned is None and used is None:
        return False
    if planned is None or used is None:
        known = list(planned if planned is not None else used)
        return any(not math.isclose(w, known[0], rel_tol=1e-9) for w in known)
    if len(planned) != len(used):
        return True
    p, u = sum(planned), sum(used)
    return any(not math.isclose(a / p, b / u, rel_tol=1e-9) for a, b in zip(planned, used))


def plan_hash(plan: Union[AnalysisPlan, Dict[str, Any]]) -> str:
    """The plan's SHA-256 hash (``AnalysisPlan.plan_hash``), to record before the data."""
    return as_plan(plan).plan_hash()


__all__ = ["Resolved", "as_plan", "check", "plan_hash", "resolve"]
