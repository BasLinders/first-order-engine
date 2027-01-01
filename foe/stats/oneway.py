"""
The one-way model y ~ group, computed from group sums.

With one categorical factor, OLS fitted values are the group means and each
row's leverage is 1 / n_g, so residuals, the ANOVA table and studentized
residuals all have closed forms. r_validation checks them against an
independent implementation.

Row-aligned functions take values and labels of equal length. Rows where the
value or the label is missing are left out of the fit and get nan in the
output, so the result always lines up with the input rows.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from foe.stats.distributions import f


@dataclass(frozen=True)
class OneWayAnova:
    ss_between: float
    ss_within: float
    df_between: int
    df_within: int
    f_stat: float
    p_value: float


def _fit(values, labels):
    """
    Group structure of the complete rows. Returns (valid, y, codes, n_g,
    mean_g): the complete-row mask, their values, a dense group index per
    complete row, and the size and mean of each group that has a complete row.
    """
    y_all = np.asarray(values, dtype=float)
    raw_codes, _ = pd.factorize(pd.Series(labels).to_numpy(), use_na_sentinel=True)
    if y_all.shape != raw_codes.shape:
        raise ValueError("values and labels must have the same length.")
    valid = (raw_codes >= 0) & ~np.isnan(y_all)
    y = y_all[valid]
    # Re-index so groups without any complete row don't count toward k.
    _, codes = np.unique(raw_codes[valid], return_inverse=True)
    n_g = np.bincount(codes).astype(float)
    mean_g = np.bincount(codes, weights=y) / n_g if y.size else np.array([])
    return valid, y, codes, n_g, mean_g


def residuals(values, labels) -> np.ndarray:
    """Row-aligned residuals y - mean(y in its group); nan for incomplete rows."""
    valid, y, codes, _, mean_g = _fit(values, labels)
    out = np.full(valid.shape, np.nan)
    out[valid] = y - mean_g[codes]
    return out


def studentized_residuals_internal(values, labels) -> np.ndarray:
    """
    Row-aligned internally studentized residuals e / (s * sqrt(1 - h)), with
    s^2 = SS_within / (N - k) and leverage h = 1 / n_g. A row alone in its
    group (h = 1) or a fit with N = k gives nan. Incomplete rows get nan.
    """
    valid, y, codes, n_g, mean_g = _fit(values, labels)
    out = np.full(valid.shape, np.nan)
    if y.size == 0:
        return out
    e = y - mean_g[codes]
    df_within = y.size - n_g.size
    h = 1.0 / n_g[codes]
    with np.errstate(divide="ignore", invalid="ignore"):
        mse = float(np.sum(e * e)) / df_within if df_within > 0 else np.nan
        out[valid] = e / np.sqrt(mse * (1.0 - h))
    return out


def centred_means(arrs: Sequence[np.ndarray]) -> np.ndarray:
    """
    Each group's mean minus the pooled mean, computed from the values with the pooled mean
    subtracted first (roadmap C1.4, docs/dev/design/property-tests.md section 4.1). Tests of
    means depend only on these differences, but group means taken from values near 1e12 keep
    that offset's rounding, and their differences lose digits far beyond the inputs' own.
    Variances and within-group sums need no such step: each subtracts its own group's mean.
    """
    arrs = [np.asarray(a, dtype=float) for a in arrs]
    if not arrs or sum(a.size for a in arrs) == 0:
        return np.array([a.mean() if a.size else np.nan for a in arrs])
    shift = float(np.concatenate(arrs).mean())
    if not np.isfinite(shift):
        shift = 0.0
    return np.array([(a - shift).mean() if a.size else np.nan for a in arrs])


def anova(groups: Sequence[Sequence[float]]) -> OneWayAnova:
    """
    One-way ANOVA F test across groups (each an array of values, no missing
    values). Equal to type I/II/III sums of squares, since there is one factor.
    """
    arrs = [np.asarray(g, dtype=float) for g in groups]
    if len(arrs) < 2 or any(a.size == 0 for a in arrs):
        raise ValueError("anova needs at least two non-empty groups.")
    n = np.array([a.size for a in arrs], dtype=float)
    means = centred_means(arrs)
    grand = float(np.sum(n * means) / n.sum())
    ss_between = float(np.sum(n * (means - grand) ** 2))
    ss_within = float(sum(np.sum((a - a.mean()) ** 2) for a in arrs))
    df_between = len(arrs) - 1
    df_within = int(n.sum()) - len(arrs)
    if df_within <= 0:
        return OneWayAnova(ss_between, ss_within, df_between, df_within, float("nan"), float("nan"))
    # numpy division: zero within-group variance gives F = inf (p = 0), or
    # nan when the group means are also equal, instead of raising.
    with np.errstate(divide="ignore", invalid="ignore"):
        f_stat = float(np.float64(ss_between / df_between) / \
                       np.float64(ss_within / df_within))
    p_value = float(f.sf(f_stat, df_between, df_within))
    return OneWayAnova(ss_between, ss_within, df_between, df_within, f_stat, p_value)


@dataclass(frozen=True)
class WelchTest:
    f_stat: float
    df1: float
    df2: float
    p_value: float


def welch_from_summaries(means, mean_variances, dfs) -> WelchTest:
    """
    Welch's (1951) heteroscedastic test that every group has the same mean, from each group's
    estimate b_g, the variance v_g of that estimate and the degrees of freedom d_g of v_g:

        w_g = 1 / v_g,  b_bar = sum w b / sum w,  lambda = sum (1 - w_g / sum w)^2 / d_g,
        F = [sum w (b - b_bar)^2 / (G - 1)] / [1 + 2 (G - 2) lambda / (G^2 - 1)],
        F ~ F(G - 1, (G^2 - 1) / (3 lambda)).

    With b_g a sample mean, v_g = s_g^2 / n_g and d_g = n_g - 1 this is Welch's ANOVA; for two
    groups F is the square of Welch's t with the Welch-Satterthwaite df.

    One group c may have v_c = 0 (e.g. a variant whose counts are all zero). F and its df are then
    their limits as v_c -> 0: b_bar = b_c, the numerator sums w (b - b_c)^2 over the other groups
    and lambda = sum of 1 / d_g over them (group c's term vanishes). For two groups this is the
    one-sample t-test of the other group's mean against b_c, with its n - 1 df.
    """
    b = np.asarray(means, dtype=float)
    v = np.asarray(mean_variances, dtype=float)
    d = np.asarray(dfs, dtype=float)
    k = b.size
    if k < 2:
        raise ValueError("Welch's test needs 2+ groups.")
    zero = v == 0
    if np.any(~(v >= 0)) or zero.sum() > 1:
        raise ValueError(
            "Welch's test needs a positive variance in every group but at most one."
        )
    if np.any(~(d[~zero] > 0)):
        raise ValueError(
            "Welch's test needs a positive df for every group with a variance.")
    if zero.any():
        rest = ~zero
        w = 1.0 / v[rest]
        lam = (1.0 / d[rest]).sum()
        numerator = (w * (b[rest] - b[zero][0]) ** 2).sum() / (k - 1)
        return _welch_result(numerator, lam, k)
    w = 1.0 / v
    w_sum = w.sum()
    centre = (w * b).sum() / w_sum
    lam = (((1.0 - w / w_sum) ** 2) / d).sum()
    numerator = (w * (b - centre) ** 2).sum() / (k - 1)
    return _welch_result(numerator, lam, k)


def _welch_result(numerator, lam, k) -> WelchTest:
    f_stat = float(numerator / (1.0 + 2.0 * (k - 2) / (k * k - 1) * lam))
    df1 = float(k - 1)
    df2 = float((k * k - 1) / (3.0 * lam))
    return WelchTest(f_stat, df1, df2, float(f.sf(f_stat, df1, df2)))
