"""
Conclusion texts of the Bayesian engine: the decision rule's label, the probability under the
priors used, and the numbers, with no action named (docs/dev/design/calibrated-statements.md,
section 5).
"""

from foe.core.wording import fmt_probability

# Thresholds of the decision rules the conclusions name (calibration gate §10).
STRONG_THRESHOLD = 0.95
LOSER_THRESHOLD = 0.10


def band(prob_beat_control: float) -> str:
    """The label of the decision rule a probability falls under."""
    if prob_beat_control >= STRONG_THRESHOLD:
        return f"Likely better (P \u2265 {STRONG_THRESHOLD:.0%})"
    if prob_beat_control <= LOSER_THRESHOLD:
        return f"Likely worse (P \u2264 {LOSER_THRESHOLD:.0%})"
    return "Inconclusive"


def multiplicity_note(num_challengers: int) -> str:
    """The note that the probabilities are not corrected, with two or more challengers."""
    if num_challengers <= 1:
        return ""
    return (
        f" It is one of {num_challengers} challengers, and the probabilities are "
        "not corrected for multiplicity."
    )


def generate_bayesian_conclusion(
    variant_name: str,
    prob_beat_control: float,
    expected_uplift: float,
    expected_risk: float,
    projection_period: int,
    num_challengers: int = 1,
) -> str:
    """
    Conclusion of one run_monetary_projection row: the decision rule's label
    (P(beat control) at least 0.95, at most 0.10, or between), the
    probability under the priors used, and the expected gain and loss over
    the projection period. It states the numbers and names no action
    (docs/dev/design/calibrated-statements.md, section 5).
    """
    return (
        f"{band(prob_beat_control)}: '{variant_name}' converts "
        f"better than the control with probability {fmt_probability(prob_beat_control)} "
        f"under the priors used. Over the next {projection_period} days the "
        f"expected gain is {expected_uplift:,.0f} and the expected loss is "
        f"{expected_risk:,.0f}."
        + multiplicity_note(num_challengers)
    )


def probability_conclusion(
    variant_name: str,
    prob_beat_control: float,
    prob_being_best: float,
    num_challengers: int = 1,
) -> str:
    """
    Conclusion of one run_probability_analysis result, where no monetary
    values are available. Kept separate from generate_bayesian_conclusion
    to avoid formatting rate differences (e.g. 0.003) as currency strings.
    """
    return (
        f"{band(prob_beat_control)}: '{variant_name}' converts "
        f"better than the control with probability {fmt_probability(prob_beat_control)} "
        f"under the priors used, and is the best arm with probability "
        f"{fmt_probability(prob_being_best)}."
        + multiplicity_note(num_challengers)
    )


def mean_conclusion(
    variant_name: str,
    prob_beat_control: float,
    prob_being_best: float,
    what: str,
    num_challengers: int = 1,
) -> str:
    """Conclusion of one result of the Bayesian model for means; ``what`` names the mean."""
    return (
        f"{band(prob_beat_control)}: '{variant_name}' has a higher mean "
        f"{what} than the control with probability {fmt_probability(prob_beat_control)} "
        f"under the priors used, and is the best arm with probability "
        f"{fmt_probability(prob_being_best)}."
        + multiplicity_note(num_challengers)
    )
