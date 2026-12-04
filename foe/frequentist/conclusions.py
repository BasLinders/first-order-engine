"""Conclusion text for frequentist results."""

from typing import Optional


def generate_conclusion_statement(
    variant_name: str,
    is_significant: bool,
    relative_lift: Optional[float],
    false_positive_risk: Optional[float] = None,
    absolute_diff: Optional[float] = None,
) -> str:
    """
    Generates a UI-agnostic summary of the results in English.

    When `false_positive_risk` is omitted (None) the original wording is
    preserved verbatim. When supplied, the wording is calibrated to that
    risk instead of asserting unconditional confidence.

    Direction is taken from `absolute_diff` when supplied, otherwise from
    `relative_lift`. `relative_lift` may be None (control rate of 0, where
    relative lift is undefined); `absolute_diff` is then required to tell
    a winner from a loser.
    """
    if not is_significant:
        return (
            f"Inconclusive / Flat: '{variant_name}' shows no statistically "
            "significant difference from the control. We cannot confidently "
            "conclude that this variant had a meaningful impact."
        )

    direction = absolute_diff if absolute_diff is not None else relative_lift
    if direction is None:
        raise ValueError(
            "absolute_diff is required when relative_lift is undefined (None)."
        )
    is_positive = direction > 0
    impact = (
        f"an observed relative impact of {relative_lift:+.2%}"
        if relative_lift is not None
        else "an undefined relative impact (the control had no conversions)"
    )

    # --- Backward-compatible path: no risk supplied -> original wording ---
    if false_positive_risk is None:
        if is_positive:
            return (
                f"Significant Positive Impact: '{variant_name}' is a clear winner "
                f"with {impact}. "
                "You can confidently roll this out."
            )
        return (
            f"Significant Negative Impact: '{variant_name}' is performing worse than control "
            f"with {impact}. "
            "You can confidently discard this variant."
        )

    # --- Risk-aware path -------------------------------------------------
    provisional = false_positive_risk > 0.20
    if is_positive:
        base = (
            f"Significant Positive Impact: '{variant_name}' shows {impact}."
        )
        tail = (
            f" The false-positive risk is {false_positive_risk:.0%} given your prior and planned effect size — "
            "treat this as provisional and consider replication before a full rollout."
            if provisional
            else f" The false-positive risk is low ({false_positive_risk:.0%}); rolling this out is well supported."
        )
        return base + tail

    base = (
        f"Significant Negative Impact: '{variant_name}' is performing worse than control "
        f"with {impact}."
    )
    tail = (
        f" The false-positive risk is {false_positive_risk:.0%} given your prior and planned effect size — "
        "confirm before discarding."
        if provisional
        else f" The false-positive risk is low ({false_positive_risk:.0%}); discarding this variant is well supported."
    )
    return base + tail
