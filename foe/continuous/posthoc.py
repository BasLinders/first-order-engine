"""
Native one-way tests and post-hocs: Welch ANOVA, eta squared, Tukey HSD,
Games-Howell, Dunn, and the LRT post-hoc result builder.
"""

import itertools
import math

import numpy as np
from scipy.stats import rankdata, studentized_range

from foe.stats import distributions as dist
from foe.core.models import PairwiseComparisonResult


def welch_anova(groups: list) -> tuple[float, float, float, float]:
    """
    Welch's heteroscedastic one-way ANOVA (Welch, 1951).

    Returns (F, df1, df2, p_value). Matches R's
    ``oneway.test(var.equal = FALSE)``.
    """
    arrs = [np.asarray(g, dtype=float) for g in groups]
    k = len(arrs)
    n = np.array([a.size for a in arrs], dtype=float)
    if k < 2 or np.any(n < 2):
        raise ValueError("Welch's ANOVA needs 2+ groups with 2+ rows each.")
    means = np.array([a.mean() for a in arrs])
    variances = np.array([a.var(ddof=1) for a in arrs])
    if np.any(variances <= 0):
        raise ValueError(
            "Welch's ANOVA is undefined when a group has zero variance."
        )

    w = n / variances
    w_sum = w.sum()
    weighted_mean = (w * means).sum() / w_sum
    lam = (((1.0 - w / w_sum) ** 2) / (n - 1.0)).sum()

    numerator = (w * (means - weighted_mean) ** 2).sum() / (k - 1)
    denominator = 1.0 + 2.0 * (k - 2) / (k ** 2 - 1) * lam
    f_stat = numerator / denominator
    df1 = float(k - 1)
    df2 = float((k ** 2 - 1) / (3.0 * lam))
    p_value = float(dist.f.sf(f_stat, df1, df2))
    return float(f_stat), df1, df2, p_value


def eta_squared(groups: list) -> float:
    """Between-group sum of squares / total sum of squares (one-way)."""
    arrs = [np.asarray(g, dtype=float) for g in groups]
    pooled = np.concatenate(arrs)
    grand = pooled.mean()
    ss_total = ((pooled - grand) ** 2).sum()
    ss_between = sum(a.size * (a.mean() - grand) ** 2 for a in arrs)
    return float(ss_between / ss_total) if ss_total > 0 else float("nan")


def _pairs(labels: list) -> list[tuple[int, int]]:
    """(i, j) index pairs with i < j; reported as labels[j] vs labels[i]."""
    return list(itertools.combinations(range(len(labels)), 2))


def tukey_hsd(
    labels: list, groups: list, alpha: float = 0.05
) -> list[PairwiseComparisonResult]:
    """
    Tukey's HSD (Tukey-Kramer for unequal n) on all pairs, using the
    pooled within-group variance. Matches R's ``TukeyHSD(aov(...))``.
    """
    arrs = [np.asarray(g, dtype=float) for g in groups]
    k = len(arrs)
    n = np.array([a.size for a in arrs], dtype=float)
    means = np.array([a.mean() for a in arrs])
    df_resid = n.sum() - k
    mse = sum(((a - a.mean()) ** 2).sum() for a in arrs) / df_resid
    q_crit = float(studentized_range.ppf(1.0 - alpha, k, df_resid))

    results = []
    for i, j in _pairs(labels):
        diff = means[j] - means[i]
        se = math.sqrt(mse / 2.0 * (1.0 / n[i] + 1.0 / n[j]))
        q = abs(diff) / se if se > 0 else float("inf")
        p = float(np.clip(studentized_range.sf(q, k, df_resid), 0.0, 1.0))
        results.append(PairwiseComparisonResult(
            comparison=f"{labels[j]} vs {labels[i]}",
            group_a=str(labels[j]), group_b=str(labels[i]),
            statistic=float(q), statistic_name="q",
            p_value=p, p_adj=p, adjustment="tukey",
            is_significant=bool(p < alpha),
            mean_diff=float(diff),
            ci_low=float(diff - q_crit * se),
            ci_high=float(diff + q_crit * se),
        ))
    return results


def games_howell(
    labels: list, groups: list, alpha: float = 0.05
) -> list[PairwiseComparisonResult]:
    """
    Games-Howell all-pairs comparison: Welch t per pair with Welch-
    Satterthwaite df, referred to the studentized range distribution.
    Suited to unequal variances (the post-hoc for Welch's ANOVA).
    """
    arrs = [np.asarray(g, dtype=float) for g in groups]
    k = len(arrs)
    n = np.array([a.size for a in arrs], dtype=float)
    means = np.array([a.mean() for a in arrs])
    v_over_n = np.array([a.var(ddof=1) for a in arrs]) / n

    results = []
    for i, j in _pairs(labels):
        diff = means[j] - means[i]
        se = math.sqrt(v_over_n[i] + v_over_n[j])
        df = (v_over_n[i] + v_over_n[j]) ** 2 / (
            v_over_n[i] ** 2 / (n[i] - 1) + v_over_n[j] ** 2 / (n[j] - 1)
        )
        t = diff / se
        p = float(np.clip(
            studentized_range.sf(math.sqrt(2.0) * abs(t), k, df), 0.0, 1.0
        ))
        crit = float(studentized_range.ppf(1.0 - alpha, k, df)) / math.sqrt(2.0)
        results.append(PairwiseComparisonResult(
            comparison=f"{labels[j]} vs {labels[i]}",
            group_a=str(labels[j]), group_b=str(labels[i]),
            statistic=float(t), statistic_name="t",
            p_value=p, p_adj=p, adjustment="games-howell",
            is_significant=bool(p < alpha),
            mean_diff=float(diff),
            ci_low=float(diff - crit * se),
            ci_high=float(diff + crit * se),
        ))
    return results


def dunn_test(
    labels: list, groups: list, alpha: float = 0.05
) -> list[PairwiseComparisonResult]:
    r"""
    Dunn's (1964) all-pairs test on mean ranks, with the tie correction,
    Bonferroni-adjusted over \(k(k-1)/2\) comparisons. The post-hoc for
    Kruskal-Wallis; two-sided p-values, matching
    ``dunn.test(method = "bonferroni", altp = TRUE)`` in R.
    """
    arrs = [np.asarray(g, dtype=float) for g in groups]
    pooled = np.concatenate(arrs)
    n_total = pooled.size
    ranks = rankdata(pooled)
    bounds = np.cumsum([0] + [a.size for a in arrs])
    mean_ranks = [ranks[bounds[g]:bounds[g + 1]].mean() for g in range(len(arrs))]

    _, tie_counts = np.unique(pooled, return_counts=True)
    tie_term = ((tie_counts ** 3 - tie_counts).sum()) / (12.0 * (n_total - 1))
    base_var = n_total * (n_total + 1) / 12.0 - tie_term

    pairs = _pairs(labels)
    m = len(pairs)
    results = []
    for i, j in pairs:
        se = math.sqrt(base_var * (1.0 / arrs[i].size + 1.0 / arrs[j].size))
        z = (mean_ranks[j] - mean_ranks[i]) / se if se > 0 else 0.0
        p = float(2.0 * dist.norm.sf(abs(z)))
        p_adj = float(min(p * m, 1.0))
        results.append(PairwiseComparisonResult(
            comparison=f"{labels[j]} vs {labels[i]}",
            group_a=str(labels[j]), group_b=str(labels[i]),
            statistic=float(z), statistic_name="z",
            p_value=p, p_adj=p_adj, adjustment="bonferroni",
            is_significant=bool(p_adj < alpha),
        ))
    return results


def _lrt_posthoc_result(
    variant, control_label, lrt_stat: float, p_val: float,
    num_comparisons: int, alpha: float,
) -> PairwiseComparisonResult:
    adj_p = float(min(p_val * num_comparisons, 1.0))
    return PairwiseComparisonResult(
        comparison=f"{variant} vs {control_label}",
        group_a=str(variant), group_b=str(control_label),
        statistic=float(lrt_stat), statistic_name="LR",
        p_value=float(p_val), p_adj=adj_p, adjustment="bonferroni",
        is_significant=bool(adj_p < alpha),
    )
