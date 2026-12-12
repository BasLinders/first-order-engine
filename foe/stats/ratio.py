r"""
Confidence intervals for a ratio of two means, \(R = \mu_a / \mu_b\).

Two constructions, derived in docs/dev/derivations/relative-lift-intervals.md:

- **Fieller's interval** (Fieller 1954, JRSS B 16(2), 175-185; checked via
  Franz 2007, arXiv:0710.2024, eqs. 3-5, and Deng, Knoblich & Lu 2018,
  arXiv:1803.06336, eq. 2). Inverts the normal test of
  \(H_0\!: \mu_a - R\mu_b = 0\) for every \(R\):

  \[
  \frac{(\hat a - R\hat b)^2}{v_a - 2R\,c_{ab} + R^2 v_b} \le z^2
  \iff A R^2 + B R + C \le 0,
  \]

  with \(A = \hat b^2 - z^2 v_b\), \(B = -2(\hat a\hat b - z^2 c_{ab})\),
  \(C = \hat a^2 - z^2 v_a\). The set is a bounded interval exactly when
  \(A > 0\), i.e. when \(\hat b\) is significantly different from zero at
  level \(z\); otherwise it is the whole line or the complement of an
  interval.

- **MOVER on the log scale with Wilson limits** for two independent binomial
  proportions (Zou & Donner 2008, Stat Med 27(10), 1693-1702, eqs. 1-2 and
  section 3.1). Each arm's Wilson limits are moved to the log scale and
  combined:

  \[
  L = \ln\hat p_a - \ln\hat p_b - \sqrt{(\ln\hat p_a - \ln l_a)^2 + (\ln u_b - \ln\hat p_b)^2},
  \]
  \[
  U = \ln\hat p_a - \ln\hat p_b + \sqrt{(\ln u_a - \ln\hat p_a)^2 + (\ln\hat p_b - \ln l_b)^2},
  \]

  then exponentiated. Undefined when either count is zero.
"""

import math
from typing import NamedTuple, Optional

from foe.stats.proportions import wilson_interval


class RatioInterval(NamedTuple):
    """Limits for a ratio. ``bounded`` is False when the set is unbounded;
    the limits are then ``(-inf, inf)``."""

    low: float
    high: float
    bounded: bool


_UNBOUNDED = RatioInterval(float("-inf"), float("inf"), False)


def fieller_interval(
    a: float, b: float, var_a: float, var_b: float, cov_ab: float, z: float
) -> RatioInterval:
    r"""
    Fieller confidence set for \(\mu_a / \mu_b\) at critical value ``z``
    (two-sided level \(1 - \alpha\) for \(z = z_{1-\alpha/2}\)).

    Returns ``(-inf, inf)`` with ``bounded=False`` when \(A \le 0\): the
    exact set is then the whole line or the complement of an interval, and
    reporting the whole line keeps the result a single pair. The caller
    decides how to flag it.

    Raises ValueError for negative variances or a negative z.
    """
    if var_a < 0 or var_b < 0:
        raise ValueError(f"Variances must be non-negative, got {var_a}, {var_b}.")
    if z < 0:
        raise ValueError(f"z must be non-negative, got {z}.")
    z2 = z * z
    qa = b * b - z2 * var_b
    if qa <= 0:
        return _UNBOUNDED
    half_b = a * b - z2 * cov_ab  # B = -2 * half_b
    qc = a * a - z2 * var_a
    # A > 0 and the observed ratio lies in the set, so the discriminant is
    # non-negative in exact arithmetic; clip round-off.
    disc = max(half_b * half_b - qa * qc, 0.0)
    root = math.sqrt(disc)
    return RatioInterval((half_b - root) / qa, (half_b + root) / qa, True)


def mover_log_ratio_interval(
    count_a: float, nobs_a: float, count_b: float, nobs_b: float, alpha: float
) -> Optional[RatioInterval]:
    r"""
    Two-sided \(1 - \alpha\) interval for \(p_a / p_b\) from two independent
    binomial samples: MOVER on the log scale with Wilson limits.

    Returns None when either count is zero, where the log-scale construction
    is undefined. Zou & Donner substitute \(1/(2n)\) for zero counts in their
    evaluation only; FOE does not adopt that convention.
    """
    if count_a <= 0 or count_b <= 0:
        return None
    pa, pb = count_a / nobs_a, count_b / nobs_b
    la, ua = wilson_interval(count_a, nobs_a, alpha)
    lb, ub = wilson_interval(count_b, nobs_b, alpha)
    ln_pa, ln_pb = math.log(pa), math.log(pb)
    centre = ln_pa - ln_pb
    low = centre - math.sqrt((ln_pa - math.log(la)) ** 2 + (math.log(ub) - ln_pb) ** 2)
    high = centre + math.sqrt((math.log(ua) - ln_pa) ** 2 + (ln_pb - math.log(lb)) ** 2)
    return RatioInterval(math.exp(low), math.exp(high), True)
