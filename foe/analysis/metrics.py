"""
Secondary and guardrail metrics of ``analyze()`` (roadmap item B3; derivation note
docs/dev/derivations/metric-roles-rope.md, sections 3-5 and decisions 2-8).

``effects`` reads one ``MetricEffect`` per challenger from a result of any engine: the estimate,
the interval with the one-sided level of each end, the two-sided p-value and, from the mixture
sequential test, the e-value exp(LLR) at the last look. It computes no statistic: every number is
a field of the result, turned to the metric's direction.

``secondary_metrics`` corrects the p-values of every secondary metric and challenger together
(Holm by default); ``guardrail_metrics`` gives each guardrail its outcome from the interval's ends
against -margin, with no correction across guardrails (an intersection-union test).

``rope_status`` places an effect's interval against a region of practical equivalence (B4; note
section 6.1); a secondary whose spec has a ROPE gets one status per challenger.
"""

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from foe.core.models import (
    AlternativeHypothesis,
    AnalysisResult,
    BayesianResult,
    BoschlooResult,
    ContinuousMetricResult,
    Correction,
    EffectScale,
    FrequentistResult,
    GroupSequentialMeanTrajectory,
    GroupSequentialTrajectory,
    GuardrailMetric,
    GuardrailOutcome,
    MetricDirection,
    MetricEffect,
    RiskFlag,
    RopeStatus,
    SecondaryMetric,
    SequentialMeanTrajectory,
    SequentialTrajectory,
)
from foe.core.models.flags import ordered_flags
from foe.core.models.metrics import MetricSpec
from foe.stats.multiple_testing import benjamini_hochberg, benjamini_yekutieli, e_bh, holm

_ADJUST = {
    Correction.HOLM: holm,
    Correction.BENJAMINI_HOCHBERG: benjamini_hochberg,
    Correction.BENJAMINI_YEKUTIELI: benjamini_yekutieli,
}
_TRAJECTORIES = (
    SequentialTrajectory, GroupSequentialTrajectory, SequentialMeanTrajectory,
    GroupSequentialMeanTrajectory,
)
_ONE_COMPARISON = (FrequentistResult, BoschlooResult, BayesianResult) + _TRAJECTORIES
# Tolerance when comparing a source's level with the primary's.
_LEVEL_TOL = 1e-9


class Source:
    """One metric's result as read: its effects (raw orientation), level and flags."""

    def __init__(self, effects: List[MetricEffect], alpha: Optional[float], one_sided: bool,
                 flags: List[RiskFlag]):
        self.effects = effects
        self.alpha = alpha
        self.one_sided = one_sided
        self.flags = flags


# --------------------------------------------------------------------- #
#  Reading a result
# --------------------------------------------------------------------- #

def read(result: Any, scale: EffectScale, name: str) -> Source:
    """
    The effects of ``result`` on ``scale``, one per challenger, as the result reports them.

    Takes an ``AnalysisResult``, a ``ContinuousMetricResult``, a list of ``MetricEffect`` (taken
    as given, on ``scale``), or a list of comparisons of one kind: ``FrequentistResult``,
    ``BoschlooResult``, ``BayesianResult`` or a sequential or group-sequential trajectory (of
    rates or of means).
    """
    if isinstance(result, AnalysisResult):
        rates = {arm.label: arm.rate for arm in result.arms}
        return _comparisons(result.comparisons, scale, name, "comparisons", rates)
    if isinstance(result, ContinuousMetricResult):
        return _continuous(result, scale, name)
    if isinstance(result, _ONE_COMPARISON):
        result = [result]
    if isinstance(result, (list, tuple)) and result:
        if all(isinstance(e, MetricEffect) for e in result):
            return _given(list(result), scale, name)
        kinds = {type(c) for c in result}
        if len(kinds) == 1 and next(iter(kinds)) in _ONE_COMPARISON:
            return _comparisons(list(result), scale, name, "", None)
    raise ValueError(
        f"metric {name!r}: cannot read {type(result).__name__}; give an AnalysisResult, a "
        "ContinuousMetricResult, a list of MetricEffect, or a list of comparisons of one kind."
    )


def _given(effects: List[MetricEffect], scale: EffectScale, name: str) -> Source:
    wrong = [e.variant for e in effects if e.scale != scale]
    if wrong:
        raise ValueError(f"metric {name!r}: effects of {wrong} are not on the {scale.value} scale.")
    return Source(effects, None, False, [])


def _side(alpha_pc: Optional[float], alternative: Optional[AlternativeHypothesis],
          halve: bool) -> Tuple[Optional[float], bool]:
    """One-sided level of each interval end, and whether the test is one-sided."""
    one_sided = alternative not in (None, AlternativeHypothesis.TWO_SIDED)
    if alpha_pc is None:
        return None, one_sided
    return (alpha_pc / 2.0 if halve and not one_sided else alpha_pc), one_sided


def _comparisons(items: list, scale: EffectScale, name: str, prefix: str,
                 rates: Optional[Dict[str, float]]) -> Source:
    effects, flags, alphas, one_sided = [], [], set(), False
    for i, c in enumerate(items):
        path = f"{prefix}[{i}]"
        settings = c.analysis_settings
        alphas.add(settings.alpha)
        flags += list(c.risk_flags)
        if isinstance(c, (FrequentistResult, BoschlooResult)):
            effect, sided = _fixed(c, scale, name, path, rates)
        elif isinstance(c, BayesianResult):
            effect, sided = _bayesian(c, scale, path, rates), False
        else:
            effect, sided = _trajectory(c, scale, name, path)
        one_sided = one_sided or sided
        effects.append(effect)
    alpha = next(iter(alphas)) if len(alphas) == 1 else None
    return Source(effects, alpha, one_sided, flags)


def _fixed(c, scale: EffectScale, name: str, path: str,
           rates: Optional[Dict[str, float]]) -> Tuple[MetricEffect, bool]:
    settings = c.analysis_settings
    alpha_pc = settings.alpha_per_comparison
    if alpha_pc is None:
        alpha_pc = c.alpha if isinstance(c, BoschlooResult) else settings.alpha
    side, one_sided = _side(alpha_pc, settings.alternative, halve=True)
    if scale == EffectScale.DIFFERENCE:
        ci, field = c.ci_diff, f"{path}.ci_diff"
        if isinstance(c, BoschlooResult):
            estimate = c.absolute_diff
        elif rates is not None and c.control_label in rates:
            estimate = c.conversion_rate - rates[c.control_label]
        else:
            estimate = None
    else:
        ci, field, estimate = c.ci_relative, f"{path}.ci_relative", c.uplift
    return MetricEffect(
        variant=c.variant_label, control=c.control_label, scale=scale, estimate=estimate,
        ci=_finite_pair(ci), alpha_side=side if ci is not None else None, p_value=c.p_value,
        field=field,
    ), one_sided


def _bayesian(c: BayesianResult, scale: EffectScale, path: str,
              rates: Optional[Dict[str, float]]) -> MetricEffect:
    """The equal-tailed posterior interval at credible_level (B4); no p-value. A result without
    the interval (written before B4) gives an effect without one."""
    if scale == EffectScale.DIFFERENCE:
        ci, field = c.ci_diff, f"{path}.ci_diff"
        estimate = (rates[c.variant_label] - rates[c.control_label]
                    if rates is not None and c.control_label in rates else None)
    else:
        ci, field = c.ci_relative, f"{path}.ci_relative"
        estimate = (rates[c.variant_label] / rates[c.control_label] - 1.0
                    if rates is not None and rates.get(c.control_label) else None)
    ci = _finite_pair(ci)
    side = (1.0 - c.credible_level) / 2.0 if ci is not None and c.credible_level else None
    return MetricEffect(
        variant=c.variant_label, control=c.control_label, scale=scale, estimate=estimate,
        ci=ci if side is not None else None, alpha_side=side, field=field,
    )


def _trajectory(c, scale: EffectScale, name: str, path: str) -> Tuple[MetricEffect, bool]:
    if c.control_name is None:
        raise ValueError(f"metric {name!r}: a one-sample trajectory has no control.")
    settings = c.analysis_settings
    look = c.looks[-1]
    at = f"{path}.looks[{len(c.looks) - 1}]"
    mixture = isinstance(c, (SequentialTrajectory, SequentialMeanTrajectory))
    # The always-valid interval's ends each hold only Ville's bound, alpha; the repeated
    # interval of a two-sided design spends alpha / 2 on each side.
    side, one_sided = _side(settings.alpha_per_comparison, settings.alternative,
                            halve=not mixture)
    if scale == EffectScale.DIFFERENCE:
        low, high = look.ci_diff_low, look.ci_diff_high
        field = f"{at}.ci_diff_low"
    else:
        if mixture:
            raise ValueError(
                f"metric {name!r}: the mixture sequential test reports no interval for the "
                "relative lift; use scale='difference'."
            )
        low, high = look.ci_relative_low, look.ci_relative_high
        field = f"{at}.ci_relative_low"
    ci = None if low is None or high is None else _finite_pair((low, high))
    p = look.always_valid_p_value if mixture else c.repeated_p_value
    e_value = math.exp(min(look.llr, 700.0)) if mixture else None
    return MetricEffect(
        variant=c.variant_name, control=c.control_name, scale=scale,
        estimate=getattr(look, "observed_diff", None) if scale == EffectScale.DIFFERENCE else None,
        ci=ci, alpha_side=side if ci is not None else None, p_value=p, e_value=e_value,
        field=field,
    ), one_sided


def _continuous(r: ContinuousMetricResult, scale: EffectScale, name: str) -> Source:
    """A continuous result: intervals from mean_comparisons (lognormal and delta routes); the
    test's p-value per challenger only with one challenger (with more it is a global test)."""
    rows = list(r.mean_comparisons or [])
    if not rows:
        raise ValueError(
            f"metric {name!r}: the {r.test_name} result reports no effect per challenger "
            "(mean_comparisons come only from the lognormal and delta-method routes); give a "
            "list of MetricEffect from your own test instead."
        )
    # With one challenger the test is that challenger's; with more it is a global test.
    p = r.p_value if len(rows) == 1 else None
    effects = []
    for i, m in enumerate(rows):
        side = (1.0 - m.confidence_level) / 2.0
        if scale == EffectScale.DIFFERENCE:
            ci, estimate, field = (m.ci_low, m.ci_high), m.mean_diff, f"mean_comparisons[{i}].ci_low"
        else:
            ci = (m.ratio_ci_low - 1.0, m.ratio_ci_high - 1.0)
            estimate, field = m.ratio - 1.0, f"mean_comparisons[{i}].ratio_ci_low"
        effects.append(MetricEffect(
            variant=m.variant, control=m.control, scale=scale, estimate=estimate,
            ci=_finite_pair(ci), alpha_side=side, p_value=p, field=field,
        ))
    return Source(effects, r.analysis_settings.alpha, False, list(r.risk_flags))


def _finite_pair(ci: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    """An interval as reported; None when an end is NaN (undefined)."""
    if ci is None:
        return None
    low, high = float(ci[0]), float(ci[1])
    if math.isnan(low) or math.isnan(high):
        return None
    return low, high


# --------------------------------------------------------------------- #
#  Direction and arms
# --------------------------------------------------------------------- #

def oriented(effect: MetricEffect, direction: MetricDirection) -> MetricEffect:
    """The effect in the metric's direction: negated and swapped when lower is better."""
    if direction == MetricDirection.HIGHER_IS_BETTER:
        return effect
    ci = None if effect.ci is None else (-effect.ci[1], -effect.ci[0])
    estimate = None if effect.estimate is None else -effect.estimate
    return effect.model_copy(update={"ci": ci, "estimate": estimate})


def in_arm_order(source: Source, name: str, control: str, challengers: Sequence[str]
                 ) -> List[MetricEffect]:
    """The effects in the primary's challenger order, after checking they are the same arms."""
    by_variant = {}
    for e in source.effects:
        if e.control != control:
            raise ValueError(
                f"metric {name!r} compares against {e.control!r}, the primary against {control!r}."
            )
        if e.variant in by_variant:
            raise ValueError(f"metric {name!r} has two effects for {e.variant!r}.")
        by_variant[e.variant] = e
    if set(by_variant) != set(challengers):
        raise ValueError(
            f"metric {name!r} has challengers {sorted(by_variant)}, the primary "
            f"{sorted(challengers)}."
        )
    return [by_variant[v] for v in challengers]


def _check_level(source: Source, name: str, alpha: float) -> None:
    if source.alpha is not None and source.alpha > alpha + _LEVEL_TOL:
        raise ValueError(
            f"metric {name!r} was analysed at alpha {source.alpha:.4g}, above the primary's "
            f"{alpha:.4g}; analyse it at the primary's level or lower."
        )


# --------------------------------------------------------------------- #
#  Secondary metrics
# --------------------------------------------------------------------- #

def secondary_metrics(
    items: Mapping[str, Any], specs: Mapping[str, MetricSpec], correction: Correction,
    alpha: float, control: str, challengers: Sequence[str],
) -> List[SecondaryMetric]:
    """Each secondary metric's effects, with the p-values corrected across every secondary
    metric and challenger together (one family)."""
    read_in: List[Tuple[str, MetricSpec, Source, List[MetricEffect]]] = []
    for name, result in items.items():
        spec = specs[name]
        source = read(result, spec.scale, name)
        _check_level(source, name, alpha)
        if source.one_sided:
            raise ValueError(
                f"secondary metric {name!r} has a one-sided test; secondary tests are two-sided."
            )
        effects = [oriented(e, spec.direction)
                   for e in in_arm_order(source, name, control, challengers)]
        read_in.append((name, spec, source, effects))

    family = [e for _, _, _, effects in read_in for e in effects]
    if correction == Correction.E_BH:
        missing = [e.variant for e in family if e.e_value is None]
        if missing:
            raise ValueError(
                "e_bh needs an e-value for every secondary effect: only the mixture sequential "
                "test reports one."
            )
        tested = list(range(len(family)))
        adjusted = list(e_bh([e.e_value for e in family]))
    else:
        tested = [i for i, e in enumerate(family) if e.p_value is not None]
        raw = [family[i].p_value for i in tested]
        if correction == Correction.NONE:
            adjusted = raw
        else:
            adjusted = list(_ADJUST[correction](raw)) if raw else []
    by_index = {i: float(a) for i, a in zip(tested, adjusted)}

    out, k = [], 0
    for name, spec, source, effects in read_in:
        values = [by_index.get(k + j) for j in range(len(effects))]
        k += len(effects)
        statuses = None
        if spec.rope is not None:
            if all(e.ci is None for e in effects):
                raise ValueError(
                    f"secondary metric {name!r} has no {spec.scale.value} interval; a ROPE is "
                    "judged on the interval."
                )
            statuses = [rope_status(e, *spec.rope) for e in effects]
        out.append(SecondaryMetric(
            name=name, direction=spec.direction, scale=spec.scale, effects=effects,
            adjusted_p_values=values,
            significant=[None if v is None else v <= alpha for v in values],
            rope=spec.rope, rope_status=statuses,
            risk_flags=ordered_flags(source.flags),
        ))
    return out


# --------------------------------------------------------------------- #
#  Region of practical equivalence
# --------------------------------------------------------------------- #

def rope_status(effect: MetricEffect, low: float, high: float) -> RopeStatus:
    """above_rope when the interval's lower end is above ``high``, below_rope when its upper
    end is below ``low``, inside when both ends are strictly within (low, high), inconclusive
    otherwise and when the effect has no interval (note section 6.1)."""
    if effect.ci is None:
        return RopeStatus.INCONCLUSIVE
    lo, hi = effect.ci
    if lo > high:
        return RopeStatus.ABOVE_ROPE
    if hi < low:
        return RopeStatus.BELOW_ROPE
    if low < lo and hi < high:
        return RopeStatus.INSIDE
    return RopeStatus.INCONCLUSIVE


# --------------------------------------------------------------------- #
#  Guardrails
# --------------------------------------------------------------------- #

def outcome(effect: MetricEffect, margin: float) -> GuardrailOutcome:
    """non_inferior when the lower end is above -margin, regressed when the upper end is below
    it, inconclusive otherwise (note section 5.2)."""
    low, high = effect.ci
    if low > -margin:
        return GuardrailOutcome.NON_INFERIOR
    if high < -margin:
        return GuardrailOutcome.REGRESSED
    return GuardrailOutcome.INCONCLUSIVE


def guardrail_metrics(
    items: Mapping[str, Any], specs: Mapping[str, MetricSpec], alpha: float, control: str,
    challengers: Sequence[str],
) -> List[GuardrailMetric]:
    """Each guardrail's outcome per challenger, with no correction across guardrails."""
    out = []
    for name, result in items.items():
        spec = specs[name]
        source = read(result, spec.scale, name)
        _check_level(source, name, alpha)
        effects = [oriented(e, spec.direction)
                   for e in in_arm_order(source, name, control, challengers)]
        missing = [e.variant for e in effects if e.ci is None]
        if missing:
            raise ValueError(
                f"guardrail {name!r} has no {spec.scale.value} interval for {missing}; a "
                "guardrail is decided on its interval."
            )
        out.append(GuardrailMetric(
            name=name, direction=spec.direction, scale=spec.scale, margin=spec.margin,
            alpha=max(e.alpha_side for e in effects), effects=effects,
            outcomes=[outcome(e, spec.margin) for e in effects],
            harm_shown=[e.ci[1] < 0 for e in effects],
            risk_flags=ordered_flags(source.flags),
        ))
    return out


__all__ = ["guardrail_metrics", "in_arm_order", "oriented", "outcome", "read",
           "rope_status", "secondary_metrics"]
