"""
Non-compliance: the complier average causal effect (roadmap item C2.4; derivation note
docs/dev/derivations/exposure.md, section 3 and decisions 2-7).

Per arm z with n_z assigned users: y_z the conversion rate, w_z the exposure rate, and the cell
shares q11 (exposed and converted) and q01 (not exposed and converted). For a challenger against
the control, with D_Y = y_1 - y_0 and D_W = w_1 - w_0:

- the estimate is D_Y / D_W (Wald), its delta-method standard error sqrt(V) / |D_W| with V the
  variance of the adjusted outcome Y - tau W summed over the two arms;
- the interval is the set of b with (D_Y - b D_W)^2 <= z^2 (v_Y - 2 b c_YW + b^2 v_W), the
  test of each b inverted (Anderson-Rubin), which is Fieller's set for D_Y / D_W; unbounded
  exactly when the first stage is not significant, D_W^2 <= z^2 v_W;
- the relative effect is the ratio of the compliers' conversion rates with and without the
  change, pi_c E[Y(1)|c] = E[YW|1] - E[YW|0] over pi_c E[Y(0)|c] = E[Y(1-W)|0] - E[Y(1-W)|1],
  minus 1, again with Fieller's set.

Variances use n (not n - 1), as the heteroskedasticity-robust (HC0) variance of the
just-identified two-stage least squares does. The test of no effect is the primary's: the
p-value is the comparison's.
"""

import math
from typing import List, Optional, Tuple, Union

from foe.core.models import (
    AlternativeHypothesis,
    AnalysisMethod,
    AnalysisPlan,
    AnalysisResult,
    BoschlooResult,
    ComplierEffect,
    ComplierEstimate,
    Exposure,
    PlanCheck,
    PlanDeviation,
    RiskFlag,
)
from foe.core.models.flags import ordered_flags
from foe.stats.distributions import norm
from foe.stats.ratio import fieller_interval

_METHODS = (AnalysisMethod.FIXED, AnalysisMethod.EXACT)
_LINE = (float("-inf"), float("inf"))


def as_exposure(given: Union[Exposure, dict]) -> Exposure:
    """The call's exposure as a model."""
    return given if isinstance(given, Exposure) else Exposure.model_validate(given)


def _check(exposure: Exposure, result: AnalysisResult) -> None:
    arms = result.arms
    if len(exposure.exposed) != len(arms):
        raise ValueError(
            f"exposure has {len(exposure.exposed)} arms; the analysis has {len(arms)}."
        )
    for arm, n, x in zip(arms, exposure.exposed, exposure.exposed_conversions):
        if n > arm.visitors:
            raise ValueError(
                f"arm {arm.label!r}: {n} exposed users exceed its {arm.visitors} visitors."
            )
        if x > arm.conversions:
            raise ValueError(
                f"arm {arm.label!r}: {x} exposed conversions exceed its {arm.conversions} "
                "conversions."
            )
        if arm.conversions - x > arm.visitors - n:
            raise ValueError(
                f"arm {arm.label!r}: {arm.conversions - x} conversions among the "
                f"{arm.visitors - n} unexposed users."
            )


def _level(comparison) -> float:
    settings = comparison.analysis_settings
    alpha_pc = settings.alpha_per_comparison
    if alpha_pc is None:
        alpha_pc = comparison.alpha if isinstance(
            comparison, BoschlooResult) else settings.alpha
    return alpha_pc


def _sided(interval, alternative: AlternativeHypothesis) -> Tuple[float, float]:
    """A two-sided set's ends turned into the one-sided interval of ``alternative``."""
    low, high, bounded = interval
    if not bounded:
        return _LINE
    if alternative == AlternativeHypothesis.GREATER:
        return low, math.inf
    if alternative == AlternativeHypothesis.LESS:
        return -math.inf, high
    return low, high


class _Arm:
    def __init__(self, n: int, conversions: int, exposed: int, exposed_conversions: int):
        self.n = n
        self.y = conversions / n
        self.w = exposed / n
        self.q11 = exposed_conversions / n
        self.q01 = (conversions - exposed_conversions) / n
        self.var_y = self.y * (1 - self.y)
        self.var_w = self.w * (1 - self.w)
        self.cov_yw = self.q11 - self.y * self.w


def _estimate(control: _Arm, variant: _Arm, labels: Tuple[str, str], p_value: float,
              alpha_pc: float, alternative: AlternativeHypothesis) -> ComplierEstimate:
    """One challenger's complier effect at the primary's per-comparison level."""
    two_sided = alternative == AlternativeHypothesis.TWO_SIDED
    z = norm.ppf(1 - alpha_pc / 2) if two_sided else norm.ppf(1 - alpha_pc)
    pair = (control, variant)
    d_y, d_w = variant.y - control.y, variant.w - control.w
    v_y = sum(a.var_y / a.n for a in pair)
    v_w = sum(a.var_w / a.n for a in pair)
    c_yw = sum(a.cov_yw / a.n for a in pair)
    ci = _sided(fieller_interval(d_y, d_w, v_y, v_w, c_yw, z), alternative)
    estimate = wald_se = None
    if d_w != 0:
        estimate = d_y / d_w
        v_b = max(v_y - 2 * estimate * c_yw + estimate * estimate * v_w, 0.0)
        wald_se = math.sqrt(v_b) / abs(d_w)
    num = variant.q11 - control.q11
    den = control.q01 - variant.q01
    v_num = sum(a.q11 * (1 - a.q11) / a.n for a in pair)
    v_den = sum(a.q01 * (1 - a.q01) / a.n for a in pair)
    c_nd = sum(a.q11 * a.q01 / a.n for a in pair)
    ratio = _sided(fieller_interval(num, den, v_num, v_den, c_nd, z), alternative)
    ci_relative = (ratio[0] - 1, ratio[1] - 1)
    rate_control = den / d_w if d_w != 0 else None
    rate_variant = num / d_w if d_w != 0 else None
    return ComplierEstimate(
        variant=labels[1], control=labels[0],
        estimate=estimate, ci=ci, ci_bounded=math.isfinite(
            ci[0]) or math.isfinite(ci[1]),
        wald_se=wald_se,
        estimate_relative=num / den - 1 if den > 0 else None,
        ci_relative=ci_relative,
        ci_relative_bounded=math.isfinite(
            ci_relative[0]) or math.isfinite(ci_relative[1]),
        complier_share=d_w,
        complier_rate_control=rate_control, complier_rate_variant=rate_variant,
        first_stage_f=d_w * d_w / v_w if v_w > 0 else (math.inf if d_w != 0 else 0.0),
        p_value=p_value,
        alpha_side=alpha_pc / 2 if two_sided else alpha_pc,
    )


def complier_effect(result: AnalysisResult, exposure: Exposure) -> ComplierEffect:
    """The complier effect of every challenger of ``result``."""
    if result.method not in _METHODS:
        raise ValueError(
            f"exposure needs a fixed-horizon primary (fixed or exact); got {result.method.value!r}."
        )
    _check(exposure, result)
    arms = [_Arm(a.visitors, a.conversions, n, x) for a, n, x in
            zip(result.arms, exposure.exposed, exposure.exposed_conversions)]
    effects: List[ComplierEstimate] = []
    for i, comparison in enumerate(result.comparisons):
        alternative = comparison.analysis_settings.alternative or AlternativeHypothesis.TWO_SIDED
        effects.append(_estimate(
            arms[0], arms[i + 1], (result.arms[0].label, result.arms[i + 1].label),
            comparison.p_value, _level(comparison), alternative,
        ))
    return ComplierEffect(one_sided=exposure.exposed[0] == 0, effects=effects)


def _deviation(plan: Optional[AnalysisPlan]) -> Optional[PlanDeviation]:
    if plan is None or plan.exposure:
        return None
    return PlanDeviation(field="exposure", planned=None, used=True,
                         flag=RiskFlag.OPTIONS_CHANGED)


def attach_exposure(result: AnalysisResult, given: Union[Exposure, dict],
                    plan: Optional[AnalysisPlan]) -> AnalysisResult:
    """``result`` with ``complier_effect``, its flags and, for an exposure analysis the plan does
    not declare, the plan deviation."""
    effect = complier_effect(result, as_exposure(given))
    flags = list(result.risk_flags)
    if not all(e.ci_bounded for e in effect.effects):
        flags.append(RiskFlag.WEAK_INSTRUMENT)
    if not all(e.ci_relative_bounded for e in effect.effects):
        flags.append(RiskFlag.RELATIVE_INTERVAL_UNBOUNDED)
    update = {"complier_effect": effect}
    deviation = _deviation(plan)
    check = result.plan_check
    if deviation is not None and check is not None:
        update["plan_check"] = PlanCheck(plan=check.plan, plan_hash=check.plan_hash,
                                         deviations=list(
                                             check.deviations) + [deviation],
                                         follows_plan=False)
        flags.append(deviation.flag)
    update["risk_flags"] = ordered_flags(flags)
    return result.model_copy(update=update)


__all__ = ["as_exposure", "attach_exposure", "complier_effect"]
