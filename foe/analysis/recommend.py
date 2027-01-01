"""
``recommend()``: the action an ``AnalysisResult`` supports (roadmap item A2; design note
docs/dev/design/recommendation.md, sections 4-6).

A pure function of the result: it reads the comparisons' fields and copies the values it rests
on into the evidence. It computes no statistic, keeps no state and works as well on a result
read back from JSON.

Rules per challenger (note section 4):

- fixed, exact: significant with a higher rate (or mean per visitor, A12): ship; otherwise do_not_ship (a significant
  lower rate sets harm_shown). With a look_id (repeated looks), every challenger is
  continue_collecting_data.
- bayesian: P(beat control) >= 0.95 ** (1 / k) for k challengers: ship; <= 0.10:
  do_not_ship; otherwise continue_collecting_data. harm_shown at <= 1 - 0.95 ** (1 / k).
- sequential (mSPRT): the first look whose status is winner (ship) or significant_loss
  (stop_and_rollback); without one, the last look: loser or cap_reached do_not_ship, continue
  continue_collecting_data.
- group_sequential: significant with z > 0 ship, z < 0 stop_and_rollback; cap_reached
  do_not_ship; continue continue_collecting_data.

stopped_before_plan (fewer visitors than the analysis plan's, C1.2) when the used or the planned
method is fixed or exact (C1.19): every challenger is continue_collecting_data, whatever method
produced the result, harm included; the rationale keeps the used method's reading.

A challenger with ``insufficient_variance`` is continue_collecting_data. The overall action: a
gating flag gives investigate_data_quality; otherwise ship, stop_and_rollback,
continue_collecting_data, do_not_ship, the first that any challenger has.

Guardrails (B3, rule_version "4"; derivation note docs/dev/derivations/metric-roles-rope.md,
section 5.4 and decision 7): a challenger with a regressed guardrail is do_not_ship
(stop_and_rollback under a sequential method); ship needs every guardrail non_inferior, and an
inconclusive one turns it into continue_collecting_data (guardrail_inconclusive). Not applied
where the primary already holds every challenger (a look_id on a fixed-horizon test,
stopped_before_plan).

ROPE (B4, decision 11; applied before the guardrails, with the same exceptions): a ship whose
interval lies inside the ROPE is do_not_ship (significant but too small to matter); a
do_not_ship or continue_collecting_data inside it is do_not_ship as practically equivalent.
above_rope is reported, not required.
"""

from typing import List, Optional, Tuple

from foe.analysis.means import difference, is_mean, order_key
from foe.core.models import (
    AlternativeHypothesis,
    AnalysisMethod,
    AnalysisResult,
    BayesianResult,
    BoschlooResult,
    Evidence,
    EvidenceKind,
    FrequentistResult,
    GroupSequentialStatus,
    GroupSequentialMeanTrajectory,
    GroupSequentialTrajectory,
    GuardrailOutcome,
    MeanTestResult,
    Recommendation,
    RecommendedAction,
    RiskFlag,
    RopeStatus,
    SequentialStatus,
    SequentialMeanTrajectory,
    SequentialTrajectory,
    VariantRecommendation,
)
from foe.core.models.flags import ordered_flags
from foe.core.models.methods import BAYES_FAMILY_LEVEL, bayes_level
from foe.core.wording import fmt_p_value, fmt_probability

# Bayesian rules (note section 6): the family's level, split across k challengers
# (BAYES_FAMILY_LEVEL and bayes_level live in foe.core.models.methods).
BAYES_DO_NOT_SHIP = 0.10

_A = RecommendedAction
# Precedence of the overall action after the gating flags (note section 5).
_PRECEDENCE = (_A.SHIP, _A.STOP_AND_ROLLBACK,
               _A.CONTINUE_COLLECTING_DATA, _A.DO_NOT_SHIP)
_FIXED_OR_EXACT = (AnalysisMethod.FIXED, AnalysisMethod.EXACT)


def recommend(result: AnalysisResult) -> Recommendation:
    """
    The action ``result`` supports, one action per challenger, and the evidence for each.

    Args:
        result: An ``analyze()`` result (also one read back from JSON).

    Returns:
        Recommendation: ``action``; ``variants`` (the challengers it applies to, for ship
        ordered by observed rate, or for a mean by its estimated difference, highest first,
        which is not a ranking); ``by_variant`` in
        arm order with ``harm_shown`` and the evidence; ``blocking_flags`` (gating flags that
        forced investigate_data_quality); ``caveats`` (the diagnostic flags); ``rationale``.
        Whether to roll back a harmful challenger, run longer, or act on a caveat is the
        caller's decision.
    """
    k = len(result.comparisons)
    rows: List[Tuple[VariantRecommendation, str]] = []
    for i, comparison in enumerate(result.comparisons):
        rows.append(_one(result, i, comparison, difference(result, i), k))
    held_by_guardrail = False
    if result.rope is not None and not _holds_all(result):
        rows = [_roped(result, i, row, text) for i, (row, text) in enumerate(rows)]
    if result.guardrails and not _holds_all(result):
        rows = [_guarded(result, i, row, text) for i, (row, text) in enumerate(rows)]
        held_by_guardrail = any(held for _, _, held in rows)
        rows = [(row, text) for row, text, _ in rows]
    by_variant = [row for row, _ in rows]

    gating = [f for f in result.risk_flags if f.is_gating]
    caveats = [f for f in result.risk_flags if not f.is_gating]
    if gating:
        action, variants = _A.INVESTIGATE_DATA_QUALITY, []
        lead = (
            "Investigate data quality first: "
            + ", ".join(f.value for f in ordered_flags(gating))
            + ". No comparison should be acted on until it is explained; the per-challenger "
            "actions in by_variant are for the record."
        )
    else:
        action = next(a for a in _PRECEDENCE if any(r.action == a for r in by_variant))
        variants = [r.variant for r in by_variant if r.action == action]
        if action == _A.SHIP:
            key = {arm.label: order_key(result, i)
                                        for i, arm in enumerate(result.arms[1:])}
            variants.sort(key=lambda v: -key[v])
        lead = _lead(action, variants, _inside(result, variants),
                     "estimated mean" if is_mean(result) else "observed rate")
    sentences = [lead] + [text for _, text in rows]
    if result.rope is not None and _one_sided(result):
        sentences.append(
            "The test is one-sided, so its interval is open on one side and the ROPE "
            "statuses on that side cannot occur."
        )
    # stopped_before_plan sets the action when the used or the planned method is fixed or exact
    # (rule_version "3").
    acted_on = {RiskFlag.STOPPED_BEFORE_PLAN} if _held(result) else set()
    if held_by_guardrail:
        acted_on.add(RiskFlag.GUARDRAIL_INCONCLUSIVE)
    others = [f for f in caveats if f not in acted_on]
    if others:
        sentences.append(
            "Diagnostic flags, which do not change the action: "
            + ", ".join(f.value for f in ordered_flags(others))
            + "."
        )
    return Recommendation(
        action=action,
        variants=variants,
        rationale=" ".join(sentences),
        by_variant=by_variant,
        blocking_flags=gating,
        caveats=caveats,
    )


def _lead(action: RecommendedAction, variants: List[str], inside: bool = False,
          ordered_by: str = "observed rate") -> str:
    names = _join(variants)
    if action == _A.SHIP:
        if len(variants) == 1:
            return f"Ship {names}."
        return (
            f"Ship one of {names}: each beat the control, but they were not compared with "
            f"each other, so the order (by {ordered_by}) is not a ranking."
        )
    if action == _A.STOP_AND_ROLLBACK:
        return f"Stop and roll back {names}."
    if action == _A.CONTINUE_COLLECTING_DATA:
        return f"Keep collecting data for {names}."
    if inside:
        return f"Do not ship {names}: no benefit that matters was shown (inside the ROPE)."
    return f"Do not ship {names}: no benefit was shown."


def _join(names: List[str]) -> str:
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


# --------------------------------------------------------------------- #
#  ROPE
# --------------------------------------------------------------------- #

def _inside(result: AnalysisResult, variants: List[str]) -> bool:
    if result.rope is None:
        return False
    inside = {e.variant for e, s in zip(result.rope.effects, result.rope.statuses)
              if s == RopeStatus.INSIDE}
    return any(v in inside for v in variants)


def _one_sided(result: AnalysisResult) -> bool:
    alt = result.analysis_settings.alternative
    return alt is not None and alt != AlternativeHypothesis.TWO_SIDED


def _roped(
    result: AnalysisResult, i: int, row: VariantRecommendation, text: str
) -> Tuple[VariantRecommendation, str]:
    """The challenger's row after the ROPE (decision 11)."""
    if RiskFlag.INSUFFICIENT_VARIANCE in result.comparisons[i].risk_flags:
        return row, text
    rope = result.rope
    effect, status = rope.effects[i], rope.statuses[i]
    if effect.ci is None:
        return row, text
    low, high = effect.ci
    at = f"rope.effects[{i}].ci"
    span = (f"its interval ({_bound(low)}, {_bound(high)}) against the ROPE "
            f"[{_bound(rope.low)}, {_bound(rope.high)}]")
    if status == RopeStatus.INSIDE and row.action != _A.STOP_AND_ROLLBACK:
        evidence = list(row.evidence) + [
            Evidence(kind=EvidenceKind.ROPE_CI_LOW, value=low, threshold=rope.low,
                     field=f"{at}[0]"),
            Evidence(kind=EvidenceKind.ROPE_CI_HIGH, value=high, threshold=rope.high,
                     field=f"{at}[1]"),
        ]
        if row.action == _A.SHIP:
            text += (f" But {span} lies inside it: the effect is too small to matter; do not "
                     "ship.")
        else:
            # The ROPE shows what the test alone could not.
            text = text.replace("; this does not show that it has no effect.", ".")
            text += (f" Practically equivalent to the control: {span} lies inside it; do not "
                     "ship.")
        return row.model_copy(update={"action": _A.DO_NOT_SHIP, "evidence": evidence}), text
    if row.action == _A.SHIP:
        if status == RopeStatus.ABOVE_ROPE:
            text += f" Above the ROPE: {span}."
            evidence = list(row.evidence) + [
                Evidence(kind=EvidenceKind.ROPE_CI_LOW, value=low, threshold=rope.high,
                         field=f"{at}[0]")]
            return row.model_copy(update={"evidence": evidence}), text
        text += f" Not shown above the ROPE ({status.value}): {span}."
    elif status in (RopeStatus.INSIDE, RopeStatus.BELOW_ROPE):
        text += f" ROPE: {status.value}, {span}."
    return row, text


# --------------------------------------------------------------------- #
#  Guardrails
# --------------------------------------------------------------------- #

_SEQUENTIAL = (AnalysisMethod.SEQUENTIAL, AnalysisMethod.GROUP_SEQUENTIAL)


def _holds_all(result: AnalysisResult) -> bool:
    """Whether the primary already holds every challenger: a look_id on a fixed-horizon test,
    or stopped_before_plan."""
    peeking = result.method in _FIXED_OR_EXACT and result.analysis_settings.look_id is not None
    return peeking or _held(result)


def _bound(value: float) -> str:
    return f"{value:.4g}"


def _guarded(
    result: AnalysisResult, i: int, row: VariantRecommendation, text: str
) -> Tuple[VariantRecommendation, str, bool]:
    """The challenger's row after its guardrails, and whether an inconclusive one held a ship."""
    regressed, inconclusive, evidence = [], [], list(row.evidence)
    for g, guard in enumerate(result.guardrails):
        effect, state = guard.effects[i], guard.outcomes[i]
        low, high = effect.ci
        at = f"guardrails[{g}].effects[{i}].ci"
        if state == GuardrailOutcome.REGRESSED:
            regressed.append(f"{guard.name} (upper end {_bound(high)} below "
                             f"-{_bound(guard.margin)})")
            evidence.append(Evidence(kind=EvidenceKind.GUARDRAIL_CI_HIGH, value=high,
                                     threshold=-guard.margin, field=f"{at}[1]"))
        else:
            if state == GuardrailOutcome.INCONCLUSIVE:
                inconclusive.append(f"{guard.name} (lower end {_bound(low)}, margin "
                                    f"-{_bound(guard.margin)})")
            evidence.append(Evidence(kind=EvidenceKind.GUARDRAIL_CI_LOW, value=low,
                                     threshold=-guard.margin, field=f"{at}[0]"))
    name = row.variant
    if regressed:
        action = (_A.STOP_AND_ROLLBACK if result.method in _SEQUENTIAL else _A.DO_NOT_SHIP)
        text += (f" Guardrail regressed, worse by more than its margin: {_join(regressed)}; "
                 f"{'stop and roll back' if action == _A.STOP_AND_ROLLBACK else 'do not ship'} "
                 f"{name}.")
        return row.model_copy(update={"action": action, "evidence": evidence}), text, False
    if row.action == _A.SHIP and inconclusive:
        text += (f" A guardrail was not shown non-inferior: {_join(inconclusive)}; keep "
                 "collecting data before shipping.")
        held = row.model_copy(update={"action": _A.CONTINUE_COLLECTING_DATA,
                                      "evidence": evidence})
        return held, text, True
    if row.action == _A.SHIP:
        text += " Every guardrail is non-inferior."
    return row.model_copy(update={"evidence": evidence}), text, False


# --------------------------------------------------------------------- #
#  One challenger
# --------------------------------------------------------------------- #

def _one(
    result: AnalysisResult, i: int, comparison, diff: float, k: int
) -> Tuple[VariantRecommendation, str]:
    name = result.arms[i + 1].label
    path = f"comparisons[{i}]"
    if RiskFlag.INSUFFICIENT_VARIANCE in comparison.risk_flags:
        return (
            VariantRecommendation(
                variant=name, action=_A.CONTINUE_COLLECTING_DATA, harm_shown=False
            ),
            f"{name}: the test had no variance to work with (insufficient_variance); "
            "keep collecting data.",
        )
    method = result.method
    if method in _FIXED_OR_EXACT:
        return _fixed(result, name, path, comparison, diff)
    if method == AnalysisMethod.BAYESIAN:
        row, text = _bayesian(name, path, comparison, k)
    elif method == AnalysisMethod.SEQUENTIAL:
        row, text = _sequential(name, path, comparison)
    else:
        row, text = _group_sequential(name, path, comparison)
    if not _held(result):
        return row, text
    planned = _planned_method(result)
    reading = text[len(name) + 2:]
    held = VariantRecommendation(
        variant=name, action=_A.CONTINUE_COLLECTING_DATA, harm_shown=False,
        evidence=row.evidence,
    )
    return held, (
        f"{name}: the plan's {planned.value} test is valid only at its planned sample"
        f"{_planned(result)}, and a {method.value} analysis chosen after the data does not "
        "change that; keep collecting data and analyse at the planned sample with the planned "
        f"method. The {method.value} result, for the record: {reading}"
    )


def _planned_method(result: AnalysisResult) -> Optional[AnalysisMethod]:
    check = result.plan_check
    return None if check is None else check.plan.method


def _held(result: AnalysisResult) -> bool:
    """Whether stopped_before_plan holds every challenger: the used or the planned method is
    fixed or exact (C1.2 decision 9, C1.19 decision 1)."""
    if RiskFlag.STOPPED_BEFORE_PLAN not in result.risk_flags:
        return False
    return result.method in _FIXED_OR_EXACT or _planned_method(result) in _FIXED_OR_EXACT


def _fixed(
    result: AnalysisResult,
    name: str,
    path: str,
    c,
    diff: float,
) -> Tuple[VariantRecommendation, str]:
    assert isinstance(c, (FrequentistResult, BoschlooResult, MeanTestResult))
    settings = c.analysis_settings
    level = settings.alpha_per_comparison
    if level is None:
        level = c.alpha if isinstance(c, BoschlooResult) else settings.alpha
    evidence = [
        Evidence(kind=EvidenceKind.P_VALUE, value=c.p_value, threshold=level,
                 field=f"{path}.p_value"),
        Evidence(kind=EvidenceKind.DIFF_CI_LOW,
                 value=c.ci_diff[0], field=f"{path}.ci_diff[0]"),
        Evidence(kind=EvidenceKind.DIFF_CI_HIGH, value=c.ci_diff[1],
                 field=f"{path}.ci_diff[1]"),
    ]
    if c.ci_relative is not None:
        evidence.append(Evidence(kind=EvidenceKind.RELATIVE_CI_LOW, value=c.ci_relative[0],
                                 field=f"{path}.ci_relative[0]"))
    p = f"{fmt_p_value(c.p_value)}, level {level:.4g}"
    if result.analysis_settings.look_id is not None:
        row = VariantRecommendation(
            variant=name, action=_A.CONTINUE_COLLECTING_DATA, harm_shown=False,
            evidence=evidence,
        )
        return row, (
            f"{name}: a look_id marks repeated looks, where a fixed-horizon test is not valid "
            f"({p}); keep collecting data and analyse once at the planned sample without a "
            "look_id, or use a sequential method."
        )
    if _held(result):
        row = VariantRecommendation(
            variant=name, action=_A.CONTINUE_COLLECTING_DATA, harm_shown=False,
            evidence=evidence,
        )
        planned = _planned_method(result)
        if planned is None or planned == result.method:
            return row, (
                f"{name}: the analysis is before the planned sample{_planned(result)}, where a "
                f"fixed-horizon test is not valid ({p}); keep collecting data and analyse at "
                "the planned sample."
            )
        return row, (
            f"{name}: the analysis is before the planned sample{_planned(result)}, where the "
            f"{result.method.value} test used is not valid ({p}), and the plan's method is "
            f"{planned.value}; keep collecting data and analyse at the planned sample with the "
            "planned method."
        )
    what = "mean per visitor" if isinstance(c, MeanTestResult) else "rate"
    alternative = settings.alternative or AlternativeHypothesis.TWO_SIDED
    better = c.is_significant and diff > 0 and alternative != AlternativeHypothesis.LESS
    worse = c.is_significant and diff < 0 and alternative != AlternativeHypothesis.GREATER
    if better:
        action, text = _A.SHIP, f"{name}: its {what} is higher than the control's ({p})."
    elif worse:
        action = _A.DO_NOT_SHIP
        text = f"{name}: its {what} is lower than the control's ({p}); harm shown."
    else:
        action = _A.DO_NOT_SHIP
        text = (
            f"{name}: no difference from the control was detected at this sample ({p}); "
            "this does not show that it has no effect."
        )
    return VariantRecommendation(variant=name, action=action, harm_shown=worse,
                                 evidence=evidence), text


def _planned(result: AnalysisResult) -> str:
    """The visitors analysed and planned, from the plan check; empty without one."""
    check = result.plan_check
    if check is None:
        return ""
    row = next((d for d in check.deviations if d.field == "planned_visitors"), None)
    if row is None:
        return ""
    return f" ({row.used:,} of the planned {row.planned:,} visitors)"


def _bayesian(name: str, path: str, c, k: int) -> Tuple[VariantRecommendation, str]:
    assert isinstance(c, BayesianResult)
    level = bayes_level(k)
    p = c.prob_beat_control
    prob = f"P(beat control) {fmt_probability(p)}"
    harm = p <= 1.0 - level
    lvl = f"the level {level:.4g}"
    if k > 1:
        lvl += f" ({BAYES_FAMILY_LEVEL} split across {k} challengers)"
    if p >= level:
        action, threshold = _A.SHIP, level
        text = f"{name}: {prob}, at least {lvl}"
    elif p <= BAYES_DO_NOT_SHIP:
        action, threshold = _A.DO_NOT_SHIP, BAYES_DO_NOT_SHIP
        text = f"{name}: {prob}, at most {BAYES_DO_NOT_SHIP:.2f}"
    else:
        action, threshold = _A.CONTINUE_COLLECTING_DATA, level
        text = (
            f"{name}: {prob}, between {BAYES_DO_NOT_SHIP:.2f} and {lvl}; keep collecting data"
        )
    if harm:
        text += f"; harm shown (P(beat control) at most {1.0 - level:.4g})"
    evidence = [Evidence(kind=EvidenceKind.PROBABILITY_BEATS_CONTROL, value=p,
                         threshold=threshold, field=f"{path}.prob_beat_control")]
    return VariantRecommendation(variant=name, action=action, harm_shown=harm,
                                 evidence=evidence), text + "."


def _first(looks, statuses) -> Optional[int]:
    return next((j for j, look in enumerate(looks) if look.status in statuses), None)


def _metric(c) -> str:
    """What a trajectory compares, for the rationale."""
    means = (SequentialMeanTrajectory, GroupSequentialMeanTrajectory)
    return "mean per visitor" if isinstance(c, means) else "rate"


def _sequential(name: str, path: str, c) -> Tuple[VariantRecommendation, str]:
    assert isinstance(c, (SequentialTrajectory, SequentialMeanTrajectory))
    metric = _metric(c)
    looks = c.looks
    j = _first(looks, (SequentialStatus.WINNER, SequentialStatus.SIGNIFICANT_LOSS))
    if j is None:
        j = len(looks) - 1
    look = looks[j]
    at = f"{path}.looks[{j}]"
    status = SequentialStatus(look.status)
    evidence = [Evidence(kind=EvidenceKind.STATUS,
                         status=status.value, field=f"{at}.status")]
    extra, p = _interval_evidence(
        at, look, EvidenceKind.ALWAYS_VALID_P_VALUE, "always_valid_p_value",
        look.always_valid_p_value, c.analysis_settings.alpha_per_comparison, relative=False,
    )
    when = f"on {look.measurement_date}"
    if status in (SequentialStatus.WINNER, SequentialStatus.SIGNIFICANT_LOSS):
        evidence.append(Evidence(kind=EvidenceKind.LLR, value=look.llr,
                                 threshold=look.upper_bound, field=f"{at}.llr"))
        llr = f"(LLR {look.llr:.3g} >= {look.upper_bound:.3g}{p})"
        if status == SequentialStatus.WINNER:
            return VariantRecommendation(variant=name, action=_A.SHIP, harm_shown=False,
                                         evidence=evidence + extra), (
                f"{name}: crossed the boundary with a higher {metric} {when} {llr}."
            )
        return VariantRecommendation(variant=name, action=_A.STOP_AND_ROLLBACK,
                                     harm_shown=True, evidence=evidence + extra), (
            f"{name}: crossed the boundary with a lower {metric} {when} {llr}; harm shown."
        )
    if status == SequentialStatus.LOSER:
        evidence.append(Evidence(kind=EvidenceKind.LLR, value=look.llr,
                                 threshold=look.lower_bound, field=f"{at}.llr"))
        return VariantRecommendation(variant=name, action=_A.DO_NOT_SHIP, harm_shown=False,
                                     evidence=evidence + extra), (
            f"{name}: reached the futility boundary {when} "
            f"(LLR {look.llr:.3g} <= {look.lower_bound:.3g}{p}); no benefit was shown, which "
            "does not rule out a smaller effect."
        )
    evidence.append(Evidence(kind=EvidenceKind.LLR, value=look.llr,
                             threshold=look.upper_bound, field=f"{at}.llr"))
    note = f" ({p[2:]})" if p else ""
    if status == SequentialStatus.CAP_REACHED:
        return VariantRecommendation(variant=name, action=_A.DO_NOT_SHIP, harm_shown=False,
                                     evidence=evidence + extra), (
            f"{name}: reached the visitor cap {when} without crossing a boundary{note}; no "
            "benefit was shown."
        )
    return VariantRecommendation(variant=name, action=_A.CONTINUE_COLLECTING_DATA,
                                 harm_shown=False, evidence=evidence + extra), (
        f"{name}: no boundary crossed by {look.measurement_date}{note}; keep collecting data."
    )


def _interval_evidence(at, look, kind, name, p_value, level, relative: bool, p_field=None):
    """
    The sequential p-value and the interval's ends as evidence (roadmap C1.17), and the
    p-value for the rationale as "; <name with spaces> p = ..." ("" when the result predates
    them).
    """
    if p_value is None:
        return [], ""
    field = p_field or f"{at}.{name}"
    out = [Evidence(kind=kind, value=p_value, threshold=level, field=field)]
    if look.ci_diff_low is not None:
        out += [
            Evidence(kind=EvidenceKind.DIFF_CI_LOW, value=look.ci_diff_low,
                     field=f"{at}.ci_diff_low"),
            Evidence(kind=EvidenceKind.DIFF_CI_HIGH, value=look.ci_diff_high,
                     field=f"{at}.ci_diff_high"),
        ]
    if relative and getattr(look, "ci_relative_low", None) is not None:
        out.append(Evidence(kind=EvidenceKind.RELATIVE_CI_LOW, value=look.ci_relative_low,
                            field=f"{at}.ci_relative_low"))
    label = name.replace("_p_value", "").replace("_", "-")
    return out, f"; {label} {fmt_p_value(p_value)}"


def _group_sequential(name: str, path: str, c) -> Tuple[VariantRecommendation, str]:
    assert isinstance(c, (GroupSequentialTrajectory, GroupSequentialMeanTrajectory))
    metric = _metric(c)
    looks = c.looks
    j = _first(looks, (GroupSequentialStatus.SIGNIFICANT,))
    if j is None:
        j = len(looks) - 1
    look = looks[j]
    at = f"{path}.looks[{j}]"
    status = GroupSequentialStatus(look.status)
    evidence = [
        Evidence(kind=EvidenceKind.STATUS, status=status.value, field=f"{at}.status"),
        Evidence(kind=EvidenceKind.Z_SCORE, value=look.z_score, threshold=look.z_bound,
                 field=f"{at}.z_score"),
    ]
    extra, p = _interval_evidence(
        at, look, EvidenceKind.REPEATED_P_VALUE, "repeated_p_value", c.repeated_p_value,
        c.analysis_settings.alpha_per_comparison, relative=True,
        p_field=f"{path}.repeated_p_value",
    )
    evidence += extra
    when = f"on {look.measurement_date}"
    z = f"z {look.z_score:.3g}, boundary {look.z_bound:.3g}{p}"
    if status == GroupSequentialStatus.SIGNIFICANT:
        if look.z_score > 0:
            return VariantRecommendation(variant=name, action=_A.SHIP, harm_shown=False,
                                         evidence=evidence), (
                f"{name}: crossed the boundary with a higher {metric} {when} ({z})."
            )
        return VariantRecommendation(variant=name, action=_A.STOP_AND_ROLLBACK,
                                     harm_shown=True, evidence=evidence), (
            f"{name}: crossed the boundary with a lower {metric} {when} ({z}); harm shown."
        )
    if status == GroupSequentialStatus.CAP_REACHED:
        return VariantRecommendation(variant=name, action=_A.DO_NOT_SHIP, harm_shown=False,
                                     evidence=evidence), (
            f"{name}: the final look {when} did not cross the boundary ({z}); no benefit was "
            "shown."
        )
    return VariantRecommendation(variant=name, action=_A.CONTINUE_COLLECTING_DATA,
                                 harm_shown=False, evidence=evidence), (
        f"{name}: no boundary crossed by {look.measurement_date} ({z}); keep collecting data."
    )


__all__ = ["BAYES_DO_NOT_SHIP", "BAYES_FAMILY_LEVEL", "bayes_level", "recommend"]
