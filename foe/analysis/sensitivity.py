"""
Verdicts of the sensitivity checks of ``analyze()`` (roadmap item C1.1; design note
docs/dev/design/primary-analysis.md, section 3).

Each method concludes at its own level (a two-sided test at alpha per comparison, the Bayesian
rule at 0.95 ** (1 / k)), so their conclusions are compared at one level: the primary's
one-sided error per comparison, tau.

- tau: alpha per comparison / 2 for a two-sided fixed or exact primary, alpha per comparison
  for a one-sided one, 1 - 0.95 ** (1 / k) for the Bayesian primary.
- Fixed and exact verdict: benefit when p < 2 tau (two-sided; p < tau one-sided "greater") with
  a higher rate or mean; harm likewise with a lower one (one-sided "less"); none otherwise.
- Bayesian verdict: benefit when P(beat control) >= 1 - tau, harm when <= tau, none otherwise.
- untestable when the comparison has insufficient_variance; it is not compared.

The primary's verdict at tau is its A2 ship / harm_shown (except that a look_id makes A2 say
continue_collecting_data whatever the data show).
"""

from typing import List, Tuple

from foe.analysis.means import difference
from foe.analysis.recommend import bayes_level
from foe.core.models import (
    AlternativeHypothesis,
    AnalysisMethod,
    AnalysisResult,
    BayesianResult,
    BoschlooResult,
    Evidence,
    EvidenceKind,
    FrequentistResult,
    MeanTestResult,
    RiskFlag,
    Verdict,
    VerdictKind,
)
from foe.core.models.methods import FIXED_HORIZON

_V = VerdictKind


def tail_level(result: AnalysisResult) -> float:
    """The primary's one-sided error per comparison (tau)."""
    method = result.method
    if method == AnalysisMethod.BAYESIAN:
        return 1.0 - bayes_level(len(result.comparisons))
    if method not in (AnalysisMethod.FIXED, AnalysisMethod.EXACT):
        raise ValueError(f"method {method.value!r} has no sensitivity checks.")
    c = result.comparisons[0]
    settings = c.analysis_settings
    alpha = settings.alpha_per_comparison
    if alpha is None:
        alpha = c.alpha if isinstance(c, BoschlooResult) else settings.alpha
    alternative = settings.alternative or AlternativeHypothesis.TWO_SIDED
    return alpha / 2.0 if alternative == AlternativeHypothesis.TWO_SIDED else alpha


def verdict(comparison, diff: float, tau: float, path: str) -> Tuple[VerdictKind, Evidence]:
    """One comparison's verdict at tau, and the value it rests on. diff: challenger minus
    control, for its sign. path: the comparison's path in the result, e.g. 'sensitivity[0].comparisons[1]'."""
    if isinstance(comparison, BayesianResult):
        p = comparison.prob_beat_control
        evidence = Evidence(kind=EvidenceKind.PROBABILITY_BEATS_CONTROL, value=p,
                            threshold=1.0 - tau, field=f"{path}.prob_beat_control")
        if RiskFlag.INSUFFICIENT_VARIANCE in comparison.risk_flags:
            return _V.UNTESTABLE, evidence
        if p >= 1.0 - tau:
            return _V.BENEFIT, evidence
        if p <= tau:
            return _V.HARM, evidence
        return _V.NONE, evidence
    assert isinstance(comparison, (FrequentistResult, BoschlooResult, MeanTestResult))
    alternative = comparison.analysis_settings.alternative or AlternativeHypothesis.TWO_SIDED
    two_sided = alternative == AlternativeHypothesis.TWO_SIDED
    threshold = 2.0 * tau if two_sided else tau
    p = comparison.p_value
    evidence = Evidence(kind=EvidenceKind.P_VALUE, value=p, threshold=threshold,
                        field=f"{path}.p_value")
    if RiskFlag.INSUFFICIENT_VARIANCE in comparison.risk_flags:
        return _V.UNTESTABLE, evidence
    if p < threshold:
        if diff > 0 and alternative != AlternativeHypothesis.LESS:
            return _V.BENEFIT, evidence
        if diff < 0 and alternative != AlternativeHypothesis.GREATER:
            return _V.HARM, evidence
    return _V.NONE, evidence


def verdicts(result: AnalysisResult, comparisons: list, index: int) -> List[Verdict]:
    """The verdicts of sensitivity check ``index`` (its ``comparisons``) against the primary."""
    tau = tail_level(result)
    out = []
    for i, (primary, check) in enumerate(zip(result.comparisons, comparisons)):
        mine, _ = verdict(primary, difference(result, i), tau, f"comparisons[{i}]")
        theirs, evidence = verdict(check, difference(result, i, check), tau,
                                   f"sensitivity[{index}].comparisons[{i}]")
        untestable = _V.UNTESTABLE in (mine, theirs)
        out.append(Verdict(
            variant=result.arms[i + 1].label, verdict=theirs, primary_verdict=mine,
            agrees=untestable or mine == theirs, tail_level=tau, evidence=evidence,
        ))
    return out


__all__ = ["FIXED_HORIZON", "tail_level", "verdict", "verdicts"]
