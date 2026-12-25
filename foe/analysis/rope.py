"""
The primary metric's region of practical equivalence on an ``analyze()`` result (roadmap item
B4; derivation note docs/dev/derivations/metric-roles-rope.md, section 6 and decisions 9-12).

``attach_rope`` resolves the ROPE (from the call, else the plan's; one that differs from the
plan's is refused), reads each challenger's interval on the ROPE's scale from the primary's
comparisons with the reader the secondary metrics use (``foe.analysis.metrics.read``), and
returns the result with ``rope``, the settings echo and, when the plan has no ROPE, a recorded
plan deviation. It computes no statistic: a status compares the interval's ends with the limits.
"""

from typing import Any, Dict, Optional, Union

from foe.analysis.metrics import read, rope_status
from foe.core.models import (
    AnalysisPlan,
    AnalysisResult,
    PlanCheck,
    PlanDeviation,
    PrimaryRope,
    RopeSettings,
)


def resolve_rope(given: Union[RopeSettings, Dict[str, Any], None],
                 plan: Optional[AnalysisPlan]) -> Optional[RopeSettings]:
    """The ROPE used: the call's, else the plan's; a call's that differs from the plan's is
    refused (note decision 3)."""
    planned = plan.rope if plan is not None else None
    if given is None:
        return planned
    if isinstance(given, dict):
        rope = RopeSettings.model_validate(given)
    elif isinstance(given, RopeSettings):
        rope = given
    else:
        raise ValueError(f"rope takes RopeSettings (or a dict of its fields), got "
                         f"{type(given).__name__}.")
    if planned is not None and rope != planned:
        raise ValueError(
            f"rope {rope.model_dump(mode='json')} differs from the plan's "
            f"{planned.model_dump(mode='json')}."
        )
    return rope


def attach_rope(result: AnalysisResult, rope: RopeSettings,
                plan: Optional[AnalysisPlan]) -> AnalysisResult:
    """``result`` with the primary's ROPE statuses (see the module docstring)."""
    source = read(result, rope.scale, "primary")
    effects = source.effects
    if all(e.ci is None for e in effects):
        raise ValueError(
            f"the {result.method.value} result has no {rope.scale.value} interval; a ROPE is "
            "judged on the interval."
        )
    primary = PrimaryRope(
        low=rope.low, high=rope.high, scale=rope.scale, effects=effects,
        statuses=[rope_status(e, rope.low, rope.high) for e in effects],
    )
    plan_check = result.plan_check
    if plan_check is not None and plan is not None and plan.rope is None:
        deviations = list(plan_check.deviations) + [
            PlanDeviation(field="rope", planned=None, used=rope.model_dump(mode="json"))
        ]
        plan_check = PlanCheck(plan=plan_check.plan, plan_hash=plan_check.plan_hash,
                               deviations=deviations, follows_plan=False)
    settings = result.analysis_settings.model_copy(update={"rope": rope})
    return result.model_copy(update={
        "rope": primary, "analysis_settings": settings, "plan_check": plan_check,
    })


__all__ = ["attach_rope", "resolve_rope"]
