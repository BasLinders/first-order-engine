"""
Sequential p-values and confidence intervals (roadmap item C1.17): the always-valid p-value and
interval of the mixture sequential test, and the repeated p-value and interval of the
group-sequential test. Derivation and evidence: docs/dev/derivations/sequential-p-values.md.
"""

import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from foe.stats.group_sequential import repeated_p_value
from foe.stats.mixture_sequential import mixture_intervals_difference, mixture_intervals_rate
from foe.stats.sample_tests import rate_score_limit
from foe.stats.score import score_interval_difference, score_interval_ratio


def always_valid(
    llr: np.ndarray,
    frame: pd.DataFrame,
    tau: float,
    bound: float,
    baseline_cr: Optional[float],
    two_sample: bool,
) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """
    The always-valid p-value and interval of each look (docs/dev/derivations/
    sequential-p-values.md, section 2): the running minimum of min(1, exp(-llr)), and the
    running intersection of {theta : llr(theta) < bound}, or the look's own interval once the
    intersection is empty.
    """
    p_value = np.minimum.accumulate(np.minimum(1.0, np.exp(-llr)))
    n_var = frame["visitors"].to_numpy(dtype=float)
    x_var = frame["conversions"].to_numpy(dtype=float)
    if two_sample:
        n_ctrl = frame["control_visitors"].to_numpy(dtype=float)
        x_ctrl = frame["control_conversions"].to_numpy(dtype=float)
        low, high = -1.0, 1.0
    else:
        low, high = -float(baseline_cr), 1.0 - float(baseline_cr)
    if two_sample:
        own_low, own_high = mixture_intervals_difference(
            x_var, n_var, x_ctrl, n_ctrl, tau, bound)
    else:
        own_low, own_high = mixture_intervals_rate(
            x_var, n_var, float(baseline_cr), tau, bound)
    return p_value, running_intersection(own_low, own_high, low, high)


def running_intersection(
    own_low: Sequence[float],
    own_high: Sequence[float],
    low: float = -math.inf,
    high: float = math.inf,
) -> List[Tuple[float, float]]:
    """
    The intersection of each look's own interval with those before it, starting from
    [low, high]; once the intersection is empty (the effect changed during the test), each
    look's own interval (docs/dev/derivations/sequential-p-values.md, section 2.2).
    """
    out: List[Tuple[float, float]] = []
    empty = False
    for lo, hi in zip(own_low, own_high):
        own = (float(lo), float(hi))
        if not empty:
            low, high = max(low, own[0]), min(high, own[1])
            empty = low > high
        out.append(own if empty else (low, high))
    return out


def repeated_interval(
    x_var: float,
    n_var: float,
    x_ctrl: Optional[float],
    n_ctrl: Optional[float],
    baseline_cr: Optional[float],
    bound: float,
    alternative: str,
) -> Tuple[float, float, float, float]:
    """
    The repeated confidence interval at one look (docs/dev/derivations/sequential-p-values.md,
    section 3.2): {theta : |Z(theta)| < bound}, Z the skewness-corrected score of the test, for
    the difference and the relative lift, as (diff_low, diff_high, relative_low, relative_high).

    Two samples invert ``score_interval_difference`` and ``score_interval_ratio`` at z = bound;
    one sample inverts the single-rate score (``rate_score_limit``) and shifts by the baseline.
    A one-sided test keeps the bound on its side ("greater": the lower ends; "less": the upper
    ends) and the open end of the range on the other. An infinite bound, or an empty arm, gives
    the whole range: [-1, 1] and [-1, inf] for two samples, [-b, 1 - b] and [-1, 1/b - 1] for
    one sample with baseline b.
    """
    if n_ctrl is not None:
        full = (-1.0, 1.0, -1.0, math.inf)
        if not (math.isfinite(bound) and n_var > 0 and n_ctrl > 0):
            return full
        d_lo, d_hi = score_interval_difference(x_var, n_var, x_ctrl, n_ctrl, bound)
        r_lo, r_hi = score_interval_ratio(x_var, n_var, x_ctrl, n_ctrl, bound)
        ends = (d_lo, d_hi, r_lo - 1.0, r_hi - 1.0)
    else:
        b = float(baseline_cr)
        full = (-b, 1.0 - b, -1.0, 1.0 / b - 1.0)
        if not (math.isfinite(bound) and n_var > 0):
            return full
        p_lo = rate_score_limit(x_var, n_var, bound, "lower")
        p_hi = rate_score_limit(x_var, n_var, bound, "upper")
        ends = (p_lo - b, p_hi - b, p_lo / b - 1.0, p_hi / b - 1.0)
    if alternative == "greater":
        return ends[0], full[1], ends[2], full[3]
    if alternative == "less":
        return full[0], ends[1], full[2], ends[3]
    return ends


def repeated_p(
    information: Sequence[float],
    times: Sequence[float],
    spend: Callable[[float, float], float],
    statistic: float,
    sides: int,
    level: float,
    significant: bool,
) -> float:
    """
    The repeated p-value at the last of the looks with ``information`` and spending times
    ``times`` (section 3.1): ``spend(alpha, t)`` is the design's cumulative alpha at level alpha.
    Kept on the same side of ``level`` as the look's status: at most level when the look is
    significant, above it otherwise (they can differ only within the root tolerance).
    """
    if not len(information):
        return 1.0
    p = repeated_p_value(
        information, lambda a: [spend(a, t) for t in times], statistic, sides
    )
    if significant:
        return min(p, level)
    return p if p > level else float(np.nextafter(level, 1.0))
