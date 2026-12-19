"""Conclusion strings for sample size, MDE tables and power."""

from typing import Dict, List, Optional


def generate_sample_size_conclusion(
    n_per_variant: int,
    num_variants: int,
    mde_relative: float,
    power: float,
    alpha: float,
    unit_noun: str = "visitors",
) -> str:
    """Generates a definitive UI string for sample size requirements."""
    total_n = n_per_variant * num_variants
    conf = (1 - alpha) * 100
    pow_pct = power * 100
    mde_pct = mde_relative * 100

    return (
        f"Required Traffic: You need {n_per_variant:,} {unit_noun} per variant "
        f"({total_n:,} total) to reliably detect a {mde_pct:.2f}% relative difference "
        f"with {conf:.1f}% confidence and {pow_pct:.0f}% statistical power."
    )


def _challenger_phrase(n_per_challenger: List[int], unit_noun: str) -> str:
    """'4,000 visitors per challenger', or the sizes in order when they differ."""
    if len(set(n_per_challenger)) == 1:
        word = "challenger" if len(n_per_challenger) > 1 else "the challenger"
        if len(n_per_challenger) > 1:
            return f"{n_per_challenger[0]:,} {unit_noun} per {word}"
        return f"{n_per_challenger[0]:,} {unit_noun} in {word}"
    sizes = [f"{n:,}" for n in n_per_challenger]
    listed = ", ".join(sizes[:-1]) + f" and {sizes[-1]}"
    return f"{listed} {unit_noun} in the challengers, in order"


def generate_allocated_sample_size_conclusion(
    n_control: int,
    n_per_challenger: List[int],
    mde_relative: float,
    power: float,
    alpha: float,
    unit_noun: str = "visitors",
) -> str:
    """Sample size conclusion when the challengers' sizes differ from the control's."""
    total_n = n_control + sum(n_per_challenger)
    return (
        f"Required Traffic: You need {n_control:,} {unit_noun} in the control and "
        f"{_challenger_phrase(n_per_challenger, unit_noun)} ({total_n:,} total) to reliably "
        f"detect a {mde_relative * 100:.2f}% relative difference with "
        f"{(1 - alpha) * 100:.1f}% confidence and {power * 100:.0f}% statistical power."
    )


def generate_tail_sample_size_conclusion(
    n_control: int,
    n_per_challenger: List[int],
    skewness: float,
    source: str,
    history_size: Optional[int],
    growth_ratio: Optional[float],
    tail_tolerance: float,
    nominal_tail: float,
    unit_noun: str,
    binding: Optional[str] = None,
    n_control_planned: Optional[int] = None,
) -> str:
    """Conclusion for ``calculate_tail_sample_size``: the size, where the skewness
    came from, and which requirement binds when a power plan is given."""
    if n_control == 0:
        reason = "a skewness of 0" if skewness == 0 else "equal arms"
        text = (
            f"Tail Requirement: none. With {reason} the first-order error of Welch's test "
            f"in each tail vanishes, so the power calculation sets the size."
        )
    else:
        total_n = n_control + sum(n_per_challenger)
        text = (
            f"Tail Requirement: With a skewness of {skewness:.2f}, Welch's test needs "
            f"{n_control:,} {unit_noun} in the control and "
            f"{_challenger_phrase(n_per_challenger, unit_noun)} ({total_n:,} total) "
            f"before each tail's error is, to first order, within "
            f"{tail_tolerance * 100:.0f}% of its nominal {nominal_tail * 100:.2f}%. "
            f"This is a first-order size: at tight tolerances the measured error has "
            f"run up to 40% above that bound."
        )
    if source == "history":
        text += (
            f" The skewness is estimated from {history_size:,} historical values; for a "
            f"heavy-tailed metric that estimate stays low until the history has drawn the "
            f"tail, so treat the size as a lower bound."
        )
        if growth_ratio is not None:
            text += (
                f" The size from the whole history is {growth_ratio:.2f} times the size "
                f"from its first tenth (near 1 when the estimate has settled; it varies "
                f"between histories)."
            )
    if binding == "tail":
        text += (
            f" The tail requirement binds over the power calculation: plan "
            f"{n_control_planned:,} {unit_noun} in the control."
        )
    elif binding == "power":
        text += (
            f" The power calculation binds: plan {n_control_planned:,} {unit_noun} in the "
            f"control; the tail requirement is met."
        )
    return text


def generate_mde_table_conclusion(results: List[Dict[str, float]]) -> str:
    """Generates a summary string comparing a 2-week vs 6-week runtime."""
    if len(results) < 6:
        return "Insufficient data to generate a multi-week projection."

    week_2_mde = results[1]["MDE"]
    week_6_mde = results[5]["MDE"]
    if week_6_mde is None:
        return (
            "Sensitivity Projection: even 6 weeks of volume is too little to reach "
            "the target power for any lift at this variance."
        )
    if week_2_mde is None:
        return (
            "Sensitivity Projection: 2 weeks of volume is too little to reach the "
            "target power for any lift at this variance. Running for 6 weeks allows "
            f"you to detect an effect as small as {week_6_mde:.2f}%."
        )

    return (
        f"Sensitivity Projection: Running this test for 2 weeks allows you to detect a "
        f"{week_2_mde:.2f}% relative effect. Extending the test to 6 weeks increases "
        f"your sensitivity, allowing you to detect an effect as small as {week_6_mde:.2f}%."
    )


def generate_power_conclusion(
    power: float, target_power: float, expected_lift: float, unit_noun: str
) -> str:
    """Generates a definitive UI string for a power calculation."""
    lift_pct = expected_lift * 100
    if power >= target_power:
        return (
            f"Adequately Powered: With this setup, the test has a {power * 100:.1f}% "
            f"chance of detecting a {lift_pct:.2f}% relative lift in {unit_noun} — "
            f"meeting your {target_power * 100:.0f}% power target."
        )
    return (
        f"Underpowered: The test has only a {power * 100:.1f}% chance of detecting a "
        f"{lift_pct:.2f}% relative lift in {unit_noun}, below your "
        f"{target_power * 100:.0f}% target."
    )
