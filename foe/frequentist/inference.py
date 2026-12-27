"""Inference primitives: the per-comparison level across arms (Šidák, Dunnett) and the z-test
p-value."""

from typing import Sequence

from foe.core.models import AlternativeHypothesis
from foe.stats.distributions import norm
from foe.stats.dunnett import dunnett_alpha


def apply_sidak(alpha: float, num_variants: int) -> float:
    """Calculates adjusted alpha for multiple comparisons (A/B/n)."""
    num_comparisons = num_variants - 1
    if num_comparisons <= 1:
        return alpha
    return 1 - (1 - alpha) ** (1 / num_comparisons)


def apply_dunnett(
    alpha: float,
    sizes: Sequence[float],
    alternative: AlternativeHypothesis = AlternativeHypothesis.TWO_SIDED,
) -> float:
    """
    Per-comparison level of Dunnett's single-step test across arms (roadmap item C2.1;
    derivation note docs/dev/derivations/multiplicity.md, sections 3 and 4).

    ``sizes`` are the arms' sample sizes, control first. The correlation between comparisons
    comes from the sizes alone (decision 2). Arms of size 0 cannot be rejected and are left out
    of the family; with one comparison left, or an empty control, the level is ``alpha``
    (Šidák's level when the control is empty, where nothing can be rejected either way).
    One-sided tests (GREATER or LESS) use the one-sided critical value.
    """
    n_control = float(sizes[0])
    challengers = [float(n) for n in sizes[1:] if n > 0]
    if n_control <= 0:
        return apply_sidak(alpha, len(sizes))
    if len(challengers) <= 1:
        return alpha
    two_sided = AlternativeHypothesis(alternative) == AlternativeHypothesis.TWO_SIDED
    return dunnett_alpha(n_control, challengers, alpha, two_sided)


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
