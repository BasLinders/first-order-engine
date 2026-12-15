"""Inference primitives: Šidák alpha adjustment and the z-test p-value."""

from foe.core.models import AlternativeHypothesis
from foe.stats.distributions import norm


def apply_sidak(alpha: float, num_variants: int) -> float:
    """Calculates adjusted alpha for multiple comparisons (A/B/n)."""
    num_comparisons = num_variants - 1
    if num_comparisons <= 1:
        return alpha
    return 1 - (1 - alpha) ** (1 / num_comparisons)


def run_ztest(
    diff: float, se_diff: float, alternative: AlternativeHypothesis
) -> float:
    """
    Standard Z-test logic for varying tail configurations. Upper tails use
    norm.sf, which stays accurate where 1 - norm.cdf underflows to 0
    (z above ~8.3).

    A zero SE returns 1.0 (no evidence). run_synthesis avoids reaching
    this with a non-zero difference by falling back to the pooled SE.
    """
    if se_diff == 0:
        return 1.0
    return p_value_from_z(diff / se_diff, alternative)


def p_value_from_z(
    z_stat: float, alternative: AlternativeHypothesis
) -> float:
    """
    p-value of a standard-normal statistic: sf(z) for GREATER, cdf(z) for
    LESS, 2 sf(|z|) two-sided (capped at 1).
    """
    if alternative == AlternativeHypothesis.GREATER:
        return float(norm.sf(z_stat))
    elif alternative == AlternativeHypothesis.LESS:
        return float(norm.cdf(z_stat))
    else:  # TWO_SIDED
        return float(min(1.0, 2 * norm.sf(abs(z_stat))))
