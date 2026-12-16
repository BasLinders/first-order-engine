"""Conclusion text for frequentist results.

The texts follow the rules of docs/dev/design/calibrated-statements.md,
section 5: they state the test's result and quote the fields, name no action,
and never read a non-significant result as evidence of no effect.
"""

import math
from typing import Optional, Sequence


def _fmt_level(alpha: float) -> str:
    """1 - alpha as a percentage, without trailing zeros: 95%, 97.47%."""
    return f"{(1 - alpha) * 100:.4g}%"


def _fmt_pp(x: float) -> str:
    return f"{x * 100:+.2f}"


def interval_sentence(ci: Optional[Sequence[float]], alpha: Optional[float]) -> str:
    """
    One sentence that quotes the interval for the difference in rates, or ""
    when there is none. A one-sided interval (one limit infinite) is quoted
    as its bound.
    """
    if ci is None or alpha is None:
        return ""
    low, high = float(ci[0]), float(ci[1])
    if math.isnan(low) or math.isnan(high):
        return ""
    level = _fmt_level(alpha)
    if math.isinf(high) and not math.isinf(low):
        return (
            f" The {level} lower bound for the difference is {_fmt_pp(low)} "
            "percentage points."
        )
    if math.isinf(low) and not math.isinf(high):
        return (
            f" The {level} upper bound for the difference is {_fmt_pp(high)} "
            "percentage points."
        )
    if math.isinf(low) and math.isinf(high):
        return ""
    return (
        f" The {level} interval for the difference is {_fmt_pp(low)} to "
        f"{_fmt_pp(high)} percentage points."
    )


def inconclusive_statement(variant_name: str, test: str, interval: str) -> str:
    tail = (
        interval + " Effects in that range are not ruled out."
        if interval
        else " That does not show that the variant has no effect."
    )
    return (
        f"Inconclusive: {test}finds no statistically significant difference "
        f"between '{variant_name}' and the control.{tail}"
    )


def generate_conclusion_statement(
    variant_name: str,
    is_significant: bool,
    relative_lift: Optional[float],
    false_positive_risk: Optional[float] = None,
    absolute_diff: Optional[float] = None,
    ci_diff: Optional[Sequence[float]] = None,
    alpha: Optional[float] = None,
) -> str:
    """
    Generates a UI-agnostic summary of the results in English.

    Direction is taken from `absolute_diff` when supplied, otherwise from
    `relative_lift`. `relative_lift` may be None (control rate of 0, where
    relative lift is undefined); `absolute_diff` is then required to tell
    the direction of a significant result.

    With `ci_diff` and `alpha` the text quotes the interval for the
    difference (both sides, or the bound of a one-sided test). With
    `false_positive_risk` it quotes that risk and what it is conditional on.
    """
    interval = interval_sentence(ci_diff, alpha)
    if not is_significant:
        return inconclusive_statement(variant_name, "the test ", interval)

    direction = absolute_diff if absolute_diff is not None else relative_lift
    if direction is None:
        raise ValueError(
            "absolute_diff is required when relative_lift is undefined (None)."
        )
    is_positive = direction > 0
    impact = (
        f"an observed relative difference of {relative_lift:+.2%}"
        if relative_lift is not None
        else "an undefined relative difference (the control had no conversions)"
    )
    text = (
        f"Significant {'positive' if is_positive else 'negative'} difference: "
        f"'{variant_name}' converts {'better' if is_positive else 'worse'} than "
        f"the control, with {impact}.{interval}"
    )
    if false_positive_risk is not None:
        text += (
            f" The false-positive risk is {false_positive_risk:.0%}, given your "
            "prior and planned effect size."
        )
    return text
