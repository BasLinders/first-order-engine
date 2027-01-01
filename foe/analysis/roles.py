"""
Secondary and guardrail metrics attached to an ``analyze()`` result (roadmap item B3; derivation
note docs/dev/derivations/metric-roles-rope.md, decisions 2-8).

``attach`` resolves each metric's spec (from the call, else the plan; a secondary needs none),
checks that call and plan agree on it, corrects the secondary family, applies the gate from the
primary (roadmap item C2.2), decides the guardrails, and returns the result with ``secondary``,
``guardrails``, ``guardrail_inconclusive``, the settings echo and, with a plan, the plan
deviations (``metric_added_post_hoc`` for a metric the plan does not list).

The serial gate (Goeman & Solari 2010, section 6.1; docs/dev/derivations/multiplicity.md,
section 5.2) tests the secondary family only when every challenger's primary test rejects. The
primary keeps its own test and correction across arms, so over the primary and the secondaries
together the familywise error rate is at most alpha. Guardrails are not gated (section 5.5).
"""

from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from foe.analysis.metrics import guardrail_metrics, secondary_metrics
from foe.core.models import (
    AnalysisPlan,
    AnalysisResult,
    BayesianResult,
    BoschlooResult,
    Correction,
    FrequentistResult,
    GroupSequentialStatus,
    GroupSequentialMeanTrajectory,
    GroupSequentialTrajectory,
    GuardrailOutcome,
    MeanTestResult,
    MetricGate,
    MetricRole,
    MetricSpec,
    PlanCheck,
    PlanDeviation,
    RiskFlag,
    SecondaryMetric,
    SequentialStatus,
    SequentialMeanTrajectory,
    SequentialTrajectory,
)
from foe.core.models.flags import ordered_flags
from foe.core.models.methods import DEFAULT_ALPHA
from foe.core.models.plan import METRIC_CORRECTIONS, _check_metrics


def specs_of(metrics: Optional[Sequence[Union[MetricSpec, Dict[str, Any]]]],
             primary: Optional[str]) -> Dict[str, MetricSpec]:
    """The call's metric specs by name, checked as a plan's are."""
    if metrics is None:
        return {}
    if isinstance(metrics, (MetricSpec, dict)) or not isinstance(metrics, Sequence):
        raise ValueError(
            "metrics takes a list of MetricSpec (or dicts of their fields).")
    specs = [m if isinstance(m, MetricSpec)
                             else MetricSpec.model_validate(m) for m in metrics]
    _check_metrics(primary, specs, None)
    return {s.name: s for s in specs}


def _correction(given: Union[Correction, str, None], plan: Optional[AnalysisPlan]
                ) -> Correction:
    planned = plan.metric_correction if plan is not None else None
    if given is None:
        return planned or Correction.HOLM
    used = Correction(given)
    if used not in METRIC_CORRECTIONS:
        raise ValueError(
            f"metric_correction {used.value!r} is not a correction across metrics; use "
            + ", ".join(c.value for c in METRIC_CORRECTIONS) + "."
        )
    if planned is not None and used != planned:
        raise ValueError(
            f"metric_correction {used.value!r} differs from the plan's {planned.value!r}."
        )
    return used


def _gate(given: Union[MetricGate, str, None], plan: Optional[AnalysisPlan],
          result: AnalysisResult) -> MetricGate:
    """The gate used: the call's, else the plan's, else serial (none with a Bayesian primary,
    which has no test to gate on)."""
    planned = plan.metric_gate if plan is not None else None
    used = MetricGate(given) if given is not None else planned
    if planned is not None and used != planned:
        raise ValueError(
            f"metric_gate {used.value!r} differs from the plan's {planned.value!r}.")
    bayesian = any(isinstance(c, BayesianResult) for c in result.comparisons)
    if used is None:
        return MetricGate.NONE if bayesian else MetricGate.SERIAL
    if used == MetricGate.SERIAL and bayesian:
        raise ValueError(
            "metric_gate 'serial' needs a primary test that rejects; the Bayesian method has "
            "none. Use metric_gate='none'."
        )
    return used


def primary_rejects(result: AnalysisResult) -> List[bool]:
    """
    Whether each challenger's primary test rejected its null hypothesis: ``is_significant``
    for the fixed and exact tests, a look with ``winner`` or ``significant_loss`` for the
    mixture sequential test, a ``significant`` look for the group-sequential test.
    """
    out = []
    for c in result.comparisons:
        if isinstance(c, (FrequentistResult, BoschlooResult, MeanTestResult)):
            out.append(bool(c.is_significant))
        elif isinstance(c, (SequentialTrajectory, SequentialMeanTrajectory)):
            out.append(any(look.status in (SequentialStatus.WINNER,
                                           SequentialStatus.SIGNIFICANT_LOSS)
                           for look in c.looks))
        elif isinstance(c, (GroupSequentialTrajectory, GroupSequentialMeanTrajectory)):
            out.append(any(look.status == GroupSequentialStatus.SIGNIFICANT
                           for look in c.looks))
        else:
            raise ValueError(f"no primary test to gate on in {type(c).__name__}.")
    return out


def gated(seconds: List[SecondaryMetric], gate: MetricGate, result: AnalysisResult
          ) -> List[SecondaryMetric]:
    """``seconds`` after the gate: unchanged when it is open (or ``none``); otherwise each
    metric ``gated``, with no significant effect and its adjusted p-values kept."""
    if gate == MetricGate.NONE or all(primary_rejects(result)):
        return seconds
    return [m.model_copy(update={
        "gated": True,
        "significant": [None if v is None else False for v in m.significant],
    }) for m in seconds]


def _resolve(
    names: Mapping[str, MetricRole], given: Dict[str, MetricSpec], plan: Optional[AnalysisPlan]
) -> Dict[str, MetricSpec]:
    planned = {s.name: s for s in plan.metrics} if plan is not None else {}
    unused = sorted(set(given) - set(names))
    if unused:
        raise ValueError(f"metrics lists {unused}, which have no result in secondary or "
                         "guardrails.")
    out = {}
    for name, role in names.items():
        spec = given.get(name)
        if spec is not None and name in planned and spec != planned[name]:
            raise ValueError(
                f"metric {name!r} differs from the plan's: {spec.model_dump(mode='json')} "
                f"against {planned[name].model_dump(mode='json')}."
            )
        spec = spec or planned.get(name)
        if spec is None:
            if role == MetricRole.GUARDRAIL:
                raise ValueError(
                    f"guardrail {name!r} needs a MetricSpec with its margin (metrics=[...] or "
                    "the plan's metrics)."
                )
            spec = MetricSpec(name=name, role=MetricRole.SECONDARY)
        if spec.role != role:
            raise ValueError(
                f"metric {name!r} is given as {role.value} but its spec says {spec.role.value}."
            )
        out[name] = spec
    return out


def _deviations(plan: AnalysisPlan, names: Mapping[str, MetricRole]) -> List[PlanDeviation]:
    planned = {s.name: s.role for s in plan.metrics}
    out = []
    for name, role in names.items():
        if name not in planned:
            out.append(PlanDeviation(field=f"metrics.{name}", planned=None, used=role.value,
                                     flag=RiskFlag.METRIC_ADDED_POST_HOC))
    for name, role in planned.items():
        if name not in names:
            out.append(PlanDeviation(
                field=f"metrics.{name}", planned=role.value, used=None))
    return out


def attach(
    result: AnalysisResult,
    secondary: Optional[Mapping[str, Any]],
    guardrails: Optional[Mapping[str, Any]],
    metrics: Optional[Sequence[Union[MetricSpec, Dict[str, Any]]]],
    metric_correction: Union[Correction, str, None],
    plan: Optional[AnalysisPlan],
    primary: Optional[str],
    metric_gate: Union[MetricGate, str, None] = None,
) -> AnalysisResult:
    """``result`` with its secondary and guardrail metrics (see the module docstring)."""
    secondary = dict(secondary or {})
    guardrails = dict(guardrails or {})
    for label, value in (("secondary", secondary), ("guardrails", guardrails)):
        if not all(isinstance(k, str) and k for k in value):
            raise ValueError(
                f"{label} maps metric names (non-empty strings) to results.")
    both = sorted(set(secondary) & set(guardrails))
    if both:
        raise ValueError(f"metrics {both} are both secondary and guardrail.")
    if primary is not None and primary in set(secondary) | set(guardrails):
        raise ValueError(f"metric {primary!r} is the primary metric.")
    names = {**{n: MetricRole.SECONDARY for n in secondary},
             **{n: MetricRole.GUARDRAIL for n in guardrails}}
    specs = _resolve(names, specs_of(metrics, primary), plan)
    if metric_correction is not None and not secondary:
        raise ValueError(
            "metric_correction applies to secondary metrics; none were given.")
    correction = _correction(metric_correction, plan) if secondary else None
    if metric_gate is not None and not secondary:
        raise ValueError("metric_gate applies to secondary metrics; none were given.")
    gate = _gate(metric_gate, plan, result) if secondary else None

    alpha = result.analysis_settings.alpha
    alpha = DEFAULT_ALPHA if alpha is None else alpha
    control = result.arms[0].label
    challengers = [arm.label for arm in result.arms[1:]]
    seconds = gated(
        secondary_metrics(secondary, specs, correction, alpha,
                          control, challengers), gate, result
    ) if secondary else []
    guards = guardrail_metrics(guardrails, specs, alpha, control, challengers)

    flags = list(result.risk_flags)
    if any(o == GuardrailOutcome.INCONCLUSIVE for g in guards for o in g.outcomes):
        flags.append(RiskFlag.GUARDRAIL_INCONCLUSIVE)
    plan_check = result.plan_check
    if plan_check is not None:
        deviations = list(plan_check.deviations) + _deviations(plan_check.plan, names)
        flags += [d.flag for d in deviations if d.flag is not None]
        plan_check = PlanCheck(plan=plan_check.plan, plan_hash=plan_check.plan_hash,
                               deviations=deviations, follows_plan=not deviations)
    settings = result.analysis_settings.model_copy(update={
        "metric_correction": correction,
        "metric_gate": gate,
        "guardrail_alpha": max((g.alpha for g in guards), default=None),
    })
    return result.model_copy(update={
        "secondary": seconds,
        "guardrails": guards,
        "risk_flags": ordered_flags(flags),
        "analysis_settings": settings,
        "plan_check": plan_check,
    })


__all__ = ["attach", "gated", "primary_rejects", "specs_of"]
