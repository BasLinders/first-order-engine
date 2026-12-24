"""
Lin's covariate-adjusted difference in means from per-arm sums (roadmap B2,
docs/dev/derivations/sequential-means.md, section 5).

Each arm a is fitted on its own: Y = m_a + b_a (W - w) + e, with w the covariate mean over both
arms of the comparison and the slope b_a = s_WY,a / s²_W,a (0 when W is constant in the arm). The
fitted mean at w is

    m_a = Ybar_a - b_a (Wbar_a - w),

which is the treatment coefficient of the fully interacted regression (Lin 2013), as
``run_lin_adjustment`` fits it at a fixed horizon. Its variance has two parts: the residual
variance S²_a / n_a, with S²_a = s²_Y - 2 b s_WY + b² s²_W (sample variances, n - 1), and the
variance of the covariate mean, b_a² P with P = sum over both arms of (W - w)² / N² (Ye, Shao, Yi &
Zhao 2023, section 3.4; the same P as ``run_lin_adjustment``). The covariate mean is shared, so
the two arms' means have covariance b_var b_ctrl P, and

    Var(m_var - m_ctrl) = S²_var / n_var + S²_ctrl / n_ctrl + (b_var - b_ctrl)² P.

Everything comes from each arm's units, sum Y, sum Y², sum W, sum W² and sum W Y.
"""

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

# A centred sum of squares at or below this share of the raw one is round-off: the covariate is
# constant in the arm.
_CONSTANT = 1e-12


@dataclass(frozen=True)
class AdjustedMeans:
    """Elementwise over looks: each arm's adjusted mean, variance and slope, and their
    covariance. Means are nan without units, variances (and the covariance) with fewer than 2
    units in an arm."""

    estimate: np.ndarray
    control_estimate: np.ndarray
    variance_var: np.ndarray
    variance_ctrl: np.ndarray
    covariance: np.ndarray
    slope: np.ndarray
    control_slope: np.ndarray


def _arm(n, sy, syy, sw, sww, swy) -> Tuple[np.ndarray, ...]:
    """Ybar, Wbar, slope and the residual variance S² (nan below 2 units) of one arm."""
    with np.errstate(divide="ignore", invalid="ignore"):
        has = n >= 1
        n1 = np.where(has, n, 1.0)
        ybar = np.where(has, sy / n1, np.nan)
        wbar = np.where(has, sw / n1, np.nan)
        cww = sww - sw * sw / n1
        cwy = swy - sw * sy / n1
        cyy = syy - sy * sy / n1
        varying = has & (cww > _CONSTANT * np.abs(sww))
        slope = np.where(varying, cwy / np.where(varying, cww, 1.0), 0.0)
        two = n >= 2
        resid = np.maximum(cyy - 2.0 * slope * cwy + slope * slope * cww, 0.0)
        s2 = np.where(two, resid / np.where(two, n - 1.0, 1.0), np.nan)
    return ybar, wbar, slope, s2


def adjusted_means(variant: Sequence, control: Sequence) -> AdjustedMeans:
    """
    Lin's adjusted means of a challenger and the control at their common covariate mean.

    Args:
        variant: The challenger's (units, sum Y, sum Y², sum W, sum W², sum W Y), each an
            array (or scalar) over looks, sums over the arm's units.
        control: The control's, in the same order.
    """
    n_v, sy_v, syy_v, sw_v, sww_v, swy_v = (np.asarray(a, dtype=float) for a in variant)
    n_c, sy_c, syy_c, sw_c, sww_c, swy_c = (np.asarray(a, dtype=float) for a in control)
    ybar_v, wbar_v, b_v, s2_v = _arm(n_v, sy_v, syy_v, sw_v, sww_v, swy_v)
    ybar_c, wbar_c, b_c, s2_c = _arm(n_c, sy_c, syy_c, sw_c, sww_c, swy_c)
    with np.errstate(divide="ignore", invalid="ignore"):
        big_n = n_v + n_c
        nn = np.where(big_n > 0, big_n, 1.0)
        w = (sw_v + sw_c) / nn
        spread = np.maximum(sww_v + sww_c - big_n * w * w, 0.0) / (nn * nn)
        m_v = ybar_v - b_v * (wbar_v - w)
        m_c = ybar_c - b_c * (wbar_c - w)
        var_v = s2_v / np.where(n_v >= 1, n_v, 1.0) + b_v * b_v * spread
        var_c = s2_c / np.where(n_c >= 1, n_c, 1.0) + b_c * b_c * spread
        both = np.isfinite(var_v) & np.isfinite(var_c)
        cov = np.where(both, b_v * b_c * spread, np.nan)
    return AdjustedMeans(m_v, m_c, var_v, var_c, cov, b_v, b_c)


__all__ = ["AdjustedMeans", "adjusted_means"]
