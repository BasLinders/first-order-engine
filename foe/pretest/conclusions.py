"""Conclusion strings for sample size, MDE tables and power."""

from typing import List, Dict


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
        f"{target_power * 100:.0f}% target. Increase runtime or expected effect."
    )
