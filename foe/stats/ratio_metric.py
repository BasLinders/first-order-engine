"""
Ratio metrics with the delta method (roadmap B1, docs/dev/derivations/ratio-metrics.md).

A ratio metric is a ratio of totals over randomisation units: R = sum_i S_i / sum_i N_i, e.g.
average order value with S_i a user's revenue and N_i their number of orders. Units are
independent; the orders of one unit need not be. Its delta-method variance (Deng, Knoblich & Lu
2018, section 3.2, eq. (6)) is

    v = sum_i (S_i - R N_i)^2 / ((K - 1) K Nbar^2),

which needs only K and five sums: sum S, sum N, sum S^2, sum N^2 and sum S N.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from foe.stats.distributions import norm
from foe.stats.ratio import RatioInterval, fieller_interval


@dataclass(frozen=True)
class RatioEstimate:
    """One arm's ratio of totals and its delta-method variance."""

    ratio: float
    variance: float
    units: int
    denominator: float

    @property
    def se(self) -> float:
        """Standard error of the ratio."""
        return math.sqrt(self.variance)


def ratio_estimate(
    units: int,
    sum_numerator: float,
    sum_denominator: float,
    sum_numerator_sq: float,
    sum_denominator_sq: float,
    sum_cross: float,
) -> RatioEstimate:
    """
    The ratio sum_numerator / sum_denominator over ``units`` independent units, and its
    delta-method variance from the unit-level sums (eq. (6)).

    Raises:
        ValueError: With fewer than 2 units or a non-positive sum_denominator.
    """
    k = int(units)
    if k < 2:
        raise ValueError(f"A ratio metric needs at least 2 units, got {k}.")
    if not sum_denominator > 0:
        raise ValueError(f"sum_denominator must be positive, got {sum_denominator}.")
    r = sum_numerator / sum_denominator
    # sum_i (S_i - R N_i)^2, expanded; clipped at 0 against rounding.
    ss = sum_numerator_sq - 2.0 * r * sum_cross + r * r * sum_denominator_sq
    ss = max(ss, 0.0)
    nbar = sum_denominator / k
    variance = ss / ((k - 1) * k * nbar * nbar)
    return RatioEstimate(ratio=r, variance=variance, units=k, denominator=float(sum_denominator))


def ratio_estimates(
    units, sum_numerator, sum_denominator, sum_numerator_sq, sum_denominator_sq, sum_cross
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    ``ratio_estimate`` elementwise over arrays of sums, without raising: (ratio, variance,
    defined, estimable). ``defined``: at least 1 unit and a positive sum_denominator, so the
    ratio exists (else ratio is nan). ``estimable``: also at least 2 units, so the variance
    exists (else variance is nan). A mean per unit is the ratio with sum_denominator =
    sum_denominator_sq = units and sum_cross = sum_numerator; its variance is then s^2 / units.
    """
    k, s, n, ss, nn, sn = (
        np.asarray(a, dtype=float)
        for a in (units, sum_numerator, sum_denominator, sum_numerator_sq,
                  sum_denominator_sq, sum_cross)
    )
    defined = (k >= 1) & (n > 0)
    estimable = defined & (k >= 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(defined, s / np.where(defined, n, 1.0), np.nan)
        dev = np.maximum(ss - 2.0 * r * sn + r * r * nn, 0.0)
        nbar = n / np.where(defined, k, 1.0)
        variance = np.where(
            estimable, dev / np.where(estimable, (k - 1.0) * \
                                      k * nbar * nbar, 1.0), np.nan
        )
    return r, variance, defined, estimable


@dataclass(frozen=True)
class RatioComparison:
    """A challenger's ratio against the control's: difference, relative lift and the z test."""

    difference: float
    se_difference: float
    z: Optional[float]
    p_value: float
    ci_difference: tuple
    ratio: float
    ci_ratio: RatioInterval


def compare_ratios(
    variant: RatioEstimate, control: RatioEstimate, alpha: float = 0.05
) -> RatioComparison:
    """
    Two independent arms: the Wald z test of variant.ratio - control.ratio = 0 with variance
    v_variant + v_control, its two-sided 1 - alpha interval, and Fieller's interval for
    variant.ratio / control.ratio (Deng et al. 2018, eq. (2); unbounded when the control's
    ratio is not distinguishable from 0). With zero variance in both arms the test is not
    informative: z is None and the p-value is 1.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    zc = float(norm.ppf(1.0 - alpha / 2.0))
    diff = variant.ratio - control.ratio
    se = math.sqrt(variant.variance + control.variance)
    if se > 0:
        z = diff / se
        p = float(min(1.0, 2.0 * norm.sf(abs(z))))
    else:
        z = None
        p = 1.0
    fieller = fieller_interval(
        variant.ratio, control.ratio, variant.variance, control.variance, 0.0, zc
    )
    return RatioComparison(
        difference=diff,
        se_difference=se,
        z=z,
        p_value=p,
        ci_difference=(diff - zc * se, diff + zc * se),
        ratio=variant.ratio / control.ratio if control.ratio != 0 else math.inf,
        ci_ratio=fieller,
    )


__all__ = [
    "RatioComparison",
    "RatioEstimate",
    "compare_ratios",
    "ratio_estimate",
    "ratio_estimates",
]
