"""
Triggered analysis and dilution (roadmap item C2.5; derivation note
docs/dev/derivations/exposure.md, section 4 and decisions 8-11).

``analyze()`` has run the primary method on the triggered users. With the assigned users' counts
per arm (``Dilution``), for a challenger against the control:

- the site-wide effect is D_Tr * r (Deng & Hu 2015, formula (1)), D_Tr the difference of the
  triggered users' conversion rates and r the share triggered pooled over the two arms, with the
  delta-method variance r^2 Var(D_Tr) + D_Tr^2 Var(r), Var(D_Tr) unpooled and
  Var(r) = r(1 - r) / (n_0 + n_1);
- the relative site-wide effect divides by the control's all-up rate, with Fieller's interval;
  the covariance comes from the control's triggered users, who are in both
  (Cov(D_Tr, y_0) = -y_T0 (1 - y_T0) / n_0);
- the untriggered users of each arm are compared by the two-sided score test (the complement
  check of Deng & Hu, sections 3.4 and 5.4).

Over all arms, the share triggered is tested for equality by the chi-square test of independence
on the arms x (triggered, not) table at the SRM check's level; a rejection means the change moved
who triggers, and gates the result (``trigger_imbalance``).
"""

import math
from typing import List, Optional, Tuple, Union

from foe.core.models import (
    AlternativeHypothesis,
    AnalysisPlan,
    AnalysisResult,
    BoschlooResult,
    DilutedEffect,
    DilutedEstimate,
    Dilution,
    PlanCheck,
    PlanDeviation,
    RiskFlag,
)
from foe.core.models.flags import ordered_flags
from foe.stats.distributions import chi2, norm
from foe.stats.ratio import fieller_interval
from foe.stats.score import two_sample_score_z

IMBALANCE_ALPHA = 0.01


def as_dilution(given: Union[Dilution, dict]) -> Dilution:
    """The call's dilution counts as a model."""
    return given if isinstance(given, Dilution) else Dilution.model_validate(given)


def check_dilution(dilution: Dilution, labels: List[str], visitors: List[int],
                   conversions: List[int]) -> None:
    """Refuses assigned counts that do not hold the triggered ones."""
    if len(dilution.visitors) != len(visitors):
        raise ValueError(
            f"dilution has {len(dilution.visitors)} arms; the analysis has {len(visitors)}."
        )
    for label, n, x, t, xt in zip(labels, dilution.visitors, dilution.conversions, visitors,
                                  conversions):
        if t > n:
            raise ValueError(
                f"arm {label!r}: {t} triggered users exceed its {n} assigned users.")
        if xt > x:
            raise ValueError(
                f"arm {label!r}: {xt} triggered conversions exceed its {x} conversions."
            )
        if x - xt > n - t:
            raise ValueError(
                f"arm {label!r}: {x - xt} conversions among the {n - t} untriggered users."
            )


def imbalance(triggered: List[int], assigned: List[int]) -> Tuple[float, float]:
    """Pearson's chi-square test of independence of arm and triggering: statistic, p-value."""
    total, hit = sum(assigned), sum(triggered)
    stat = 0.0
    for t, n in zip(triggered, assigned):
        for observed, share in ((t, hit / total), (n - t, 1 - hit / total)):
            expected = n * share
            if expected > 0:
                stat += (observed - expected) ** 2 / expected
    return stat, float(chi2.sf(stat, len(assigned) - 1))


def _level(comparison) -> float:
    settings = comparison.analysis_settings
    alpha_pc = settings.alpha_per_comparison
    if alpha_pc is None:
        alpha_pc = comparison.alpha if isinstance(
            comparison, BoschlooResult) else settings.alpha
    return alpha_pc


def _sided(low: float, high: float, alternative: AlternativeHypothesis) -> Tuple[float, float]:
    if alternative == AlternativeHypothesis.GREATER:
        return low, math.inf
    if alternative == AlternativeHypothesis.LESS:
        return -math.inf, high
    return low, high


def _estimate(i: int, labels: List[str], t: List[int], xt: List[int], n: List[int],
              x: List[int], alpha_pc: float,
              alternative: AlternativeHypothesis) -> DilutedEstimate:
    two_sided = alternative == AlternativeHypothesis.TWO_SIDED
    z = norm.ppf(1 - alpha_pc / 2) if two_sided else norm.ppf(1 - alpha_pc)
    yt0, yt1 = xt[0] / t[0], xt[i] / t[i]
    d_tr = yt1 - yt0
    v_tr = yt0 * (1 - yt0) / t[0] + yt1 * (1 - yt1) / t[i]
    rate = (t[0] + t[i]) / (n[0] + n[i])
    v_rate = rate * (1 - rate) / (n[0] + n[i])
    estimate = d_tr * rate
    var = rate * rate * v_tr + d_tr * d_tr * v_rate
    se = math.sqrt(var)
    ci = _sided(estimate - z * se, estimate + z * se, alternative)
    y0 = x[0] / n[0]
    cov = -rate * yt0 * (1 - yt0) / n[0]
    low, high, _ = fieller_interval(estimate, y0, var, y0 * (1 - y0) / n[0], cov, z)
    ci_relative = _sided(low, high, alternative) if math.isfinite(low) else (low, high)
    u0, u1 = n[0] - t[0], n[i] - t[i]
    complement_effect = complement_p = None
    if u0 > 0 and u1 > 0:
        c0, c1 = x[0] - xt[0], x[i] - xt[i]
        complement_effect = c1 / u1 - c0 / u0
        zc = float(two_sample_score_z(c1, u1, c0, u0))
        complement_p = min(1.0, float(2 * norm.sf(abs(zc))))
    return DilutedEstimate(
        variant=labels[i], control=labels[0], trigger_rate=rate, triggered_effect=d_tr,
        estimate=estimate, se=se, ci=ci,
        estimate_relative=estimate / y0 if y0 > 0 else None,
        ci_relative=ci_relative,
        ci_relative_bounded=math.isfinite(
            ci_relative[0]) or math.isfinite(ci_relative[1]),
        alpha_side=alpha_pc / 2 if two_sided else alpha_pc,
        complement_effect=complement_effect, complement_p_value=complement_p,
    )


def diluted_effect(result: AnalysisResult, dilution: Dilution) -> DilutedEffect:
    """The site-wide effects of ``result``, an analysis of the triggered users."""
    labels = [a.label for a in result.arms]
    t = [a.visitors for a in result.arms]
    xt = [a.conversions for a in result.arms]
    check_dilution(dilution, labels, t, xt)
    n, x = list(dilution.visitors), list(dilution.conversions)
    effects = []
    for i, comparison in enumerate(result.comparisons, start=1):
        alternative = comparison.analysis_settings.alternative or AlternativeHypothesis.TWO_SIDED
        effects.append(_estimate(i, labels, t, xt, n, x,
                       _level(comparison), alternative))
    stat, p = imbalance(t, n)
    return DilutedEffect(
        trigger_rates=[ti / ni for ti, ni in zip(t, n)], imbalance_statistic=stat,
        imbalance_p_value=p, imbalance_alpha=IMBALANCE_ALPHA, effects=effects,
    )


def _deviation(plan: Optional[AnalysisPlan]) -> Optional[PlanDeviation]:
    if plan is None or plan.trigger:
        return None
    return PlanDeviation(field="trigger", planned=None, used=True, flag=RiskFlag.OPTIONS_CHANGED)


def attach_dilution(result: AnalysisResult, given: Union[Dilution, dict],
                    plan: Optional[AnalysisPlan]) -> AnalysisResult:
    """``result`` with ``dilution``, its flags and, for a triggered analysis the plan does not
    declare, the plan deviation."""
    effect = diluted_effect(result, as_dilution(given))
    flags = list(result.risk_flags)
    if effect.imbalance_p_value < effect.imbalance_alpha:
        flags.append(RiskFlag.TRIGGER_IMBALANCE)
    levels = [_level(c) for c in result.comparisons]
    if any(e.complement_p_value is not None and e.complement_p_value < level
           for e, level in zip(effect.effects, levels)):
        flags.append(RiskFlag.TRIGGER_COMPLEMENT_EFFECT)
    if not all(e.ci_relative_bounded for e in effect.effects):
        flags.append(RiskFlag.RELATIVE_INTERVAL_UNBOUNDED)
    update = {"dilution": effect}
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


__all__ = ["IMBALANCE_ALPHA", "as_dilution", "attach_dilution", "check_dilution",
           "diluted_effect", "imbalance"]
