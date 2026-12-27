"""
Decision risk: false-positive / false-negative.

The maths lives in foe.frequentist.risk (use risk.assess_risk for any
test that reports a p-value, including FPR at the observed p); these
functions delegate to it. Deliberately NOT wired into run_synthesis: the
FrequentistResult contract (see test_frequentist.py) carries inference
fields only. Call assess_result_risk from a reporting layer: it takes a
pre-specified MDE and applies the same Dunnett level as run_synthesis.
The `power` fed into these formulas must be power at that MDE, never
power at the observed effect (see foe.frequentist.power).
"""

from typing import Dict, Any, Optional

from foe.core.models import AlternativeHypothesis, ExperimentInput, FrequentistResult
from foe.frequentist import risk as _risk
from foe.frequentist.inference import apply_dunnett
from foe.frequentist.power import calculate_analytical_power


def resolve_prior_probability(
    sensitivity_mode: str = _risk.DEFAULT_SENSITIVITY_MODE,
    custom_prior: Optional[float] = None,
) -> float:
    """Prior P(H1) from a preset or custom value. See foe.frequentist.risk.resolve_prior."""
    return _risk.resolve_prior(sensitivity_mode, custom_prior)


def calculate_false_positive_risk(
    alpha: float, power: float, prior: float
) -> float:
    """Standard FPR, P(H0 | significant). See foe.frequentist.risk.false_positive_risk."""
    return _risk.false_positive_risk(alpha, power, prior)


def calculate_false_negative_discovery_rate(
    alpha: float, power: float, prior: float
) -> float:
    """FNDR, P(H1 | not significant). See foe.frequentist.risk.false_negative_discovery_rate."""
    return _risk.false_negative_discovery_rate(alpha, power, prior)


def assess_decision_risk(
    is_significant: bool,
    alpha: float,
    power: float,
    prior: float,
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
) -> Dict[str, Any]:
    """
    Selects and computes the relevant decision-risk metric:
      - significant result      -> false-positive risk (FPR)
      - non-significant result  -> false-negative discovery rate (FNDR)

    `power` must be the power to detect a pre-specified effect (see
    calculate_analytical_power), and `alpha` the per-comparison alpha
    used for the decision (Dunnett's level for A/B/n). Power at the
    observed effect makes FPR look low for every significant result and
    FNDR high for every flat one, by construction. Prefer
    assess_result_risk, which wires both correctly.

    The numeric value is identical across tails; only the label changes to
    reflect direction.
    """
    if is_significant:
        value = calculate_false_positive_risk(alpha, power, prior)
        if alternative == AlternativeHypothesis.LESS:
            label = "False Positive Risk (apparent harm may be spurious)"
        elif alternative == AlternativeHypothesis.GREATER:
            label = "False Positive Risk (apparent improvement may be spurious)"
        else:
            label = "False Positive Risk (detected difference may be spurious)"
        metric = "false_positive_risk"
    else:
        value = calculate_false_negative_discovery_rate(alpha, power, prior)
        if alternative == AlternativeHypothesis.LESS:
            label = "False Negative Discovery Rate (real harm may have been missed)"
        elif alternative == AlternativeHypothesis.GREATER:
            label = "False Negative Discovery Rate (real improvement may have been missed)"
        else:
            label = "False Negative Discovery Rate (a real difference may have been missed)"
        metric = "false_negative_discovery_rate"

    return {
        "metric": metric,
        "value": float(value),
        "label": label,
        "power": float(power),
        "prior": float(prior),
        "elevated": bool(value > 0.20),
    }


def assess_result_risk(
    data: ExperimentInput,
    result: FrequentistResult,
    mde_relative: float,
    prior: float,
    baseline_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Decision risk for one run_synthesis result, with power evaluated at a
    pre-specified relative MDE and the same per-comparison alpha that
    run_synthesis used for the decision.

    Args:
        data:          The ExperimentInput passed to run_synthesis.
        result:        One FrequentistResult from that call.
        mde_relative:  Effect size fixed in advance (e.g. the MDE from the
                       pretest plan). Never the observed lift.
        prior:         P(H1), e.g. from resolve_prior_probability.
        baseline_rate: Planned control rate. Defaults to the observed
                       control rate.

    Returns assess_decision_risk's dict plus "alpha" and "mde_relative".
    """
    labels = data.labels or [f"Variant {i}" for i in range(len(data.visitors))]
    if result.variant_label not in labels[1:]:
        raise ValueError(
            f"Result for '{result.variant_label}' does not match a challenger "
            f"in the input; challengers are {labels[1:]}."
        )
    i = labels.index(result.variant_label, 1)
    alpha = apply_dunnett(1.0 - data.confidence_level, data.visitors, data.alternative)
    if baseline_rate is None:
        baseline_rate = data.conversions[0] / data.visitors[0]

    power = calculate_analytical_power(
        baseline_rate=baseline_rate,
        n_ctrl=data.visitors[0],
        n_chal=data.visitors[i],
        mde_relative=mde_relative,
        alpha=alpha,
        alternative=data.alternative,
        reduction_factor=data.reduction_factor,
    )
    risk = assess_decision_risk(
        result.is_significant, alpha, power, prior, data.alternative
    )
    risk.update({"alpha": float(alpha), "mde_relative": float(mde_relative)})
    return risk
