"""
The region of practical equivalence (roadmap item B4; derivation note
docs/dev/derivations/metric-roles-rope.md, section 6 and decisions 9-12).

Each challenger's interval [L, U], as its method reports it, is placed against the ROPE
[low, high]: ``above_rope`` when L > high, ``below_rope`` when U < low, ``inside`` when
low < L and U < high, ``inconclusive`` otherwise or without an interval. With the reported
interval each status is a one-sided claim at the interval's ``alpha_side``; ``inside`` is the
two one-sided tests of equivalence. The Bayesian method uses its equal-tailed posterior interval.
"""

from typing import Optional, Tuple, Union

from foe.core.models.flags import ordered_flags

from foe.analysis.metrics import read
from foe.core.models import (
    AnalysisPlan,
    AnalysisResult,
    MetricEffect,
    PlanCheck,
    PlanDeviation,
    RiskFlag,
    RopeCheck,
    RopeSettings,
    RopeStatus,
)


def rope_status(effect: MetricEffect, rope: RopeSettings) -> RopeStatus:
    """Where the effect's interval lies against the ROPE (note section 6.1)."""
    if effect.ci is None:
        return RopeStatus.INCONCLUSIVE
    low, high = effect.ci
    if low > rope.high:
        return RopeStatus.ABOVE_ROPE
    if high < rope.low:
        return RopeStatus.BELOW_ROPE
    if rope.low < low and high < rope.high:
        return RopeStatus.INSIDE
    return RopeStatus.INCONCLUSIVE


def rope_check(result: AnalysisResult, rope: RopeSettings) -> RopeCheck:
    """The primary's statuses against ``rope``, one per challenger."""
    source = read(result, rope.scale, "the primary")
    effects = source.effects
    sides = [e.alpha_side for e in effects if e.alpha_side is not None]
    return RopeCheck(
        low=rope.low, high=rope.high, scale=rope.scale,
        alpha=max(sides) if sides else None,
        effects=effects,
        statuses=[rope_status(e, rope) for e in effects],
    )


def resolve_rope(
    given: Union[RopeSettings, dict, None], plan: Optional[AnalysisPlan]
) -> Tuple[Optional[RopeSettings], Optional[PlanDeviation]]:
    """
    The ROPE used: the call's, else the plan's. A call's ROPE that differs from the plan's is
    refused; one the plan does not have is a deviation flagged ``options_changed``.
    """
    rope = None
    if given is not None:
        rope = given if isinstance(
            given, RopeSettings) else RopeSettings.model_validate(given)
    planned = plan.rope if plan is not None else None
    if rope is None:
        return planned, None
    if planned is not None and rope != planned:
        raise ValueError(
            f"rope {rope.model_dump(mode='json')} differs from the plan's "
            f"{planned.model_dump(mode='json')}."
        )
    if plan is not None and planned is None:
        return rope, PlanDeviation(field="rope", planned=None, used=rope.model_dump(mode="json"),
                                   flag=RiskFlag.OPTIONS_CHANGED)
    return rope, None


def attach_rope(result: AnalysisResult, given: Union[RopeSettings, dict, None],
                plan: Optional[AnalysisPlan]) -> AnalysisResult:
    """``result`` with ``rope`` filled from the call's ROPE or the plan's, the settings echo and,
    for a ROPE the plan does not have, the plan deviation."""
    rope, deviation = resolve_rope(given, plan)
    if rope is None:
        return result
    update = {
        "rope": rope_check(result, rope),
        "analysis_settings": result.analysis_settings.model_copy(update={"rope": rope}),
    }
    check = result.plan_check
    if deviation is not None and check is not None:
        deviations = list(check.deviations) + [deviation]
        update["plan_check"] = PlanCheck(plan=check.plan, plan_hash=check.plan_hash,
                                         deviations=deviations, follows_plan=False)
        update["risk_flags"] = ordered_flags(list(result.risk_flags) + [deviation.flag])
    return result.model_copy(update=update)


__all__ = ["attach_rope", "resolve_rope", "rope_check", "rope_status"]
