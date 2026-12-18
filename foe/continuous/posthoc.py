"""
Native one-way tests and post-hocs: Welch ANOVA, eta squared, Tukey HSD,
Games-Howell, Dunn, and the LRT post-hoc result builder.
"""

import itertools
import math

import numpy as np
from scipy.stats import rankdata, studentized_range

from foe.stats import distributions as dist
from foe.stats import oneway
from foe.core.models import PairwiseComparisonResult


def welch_anova(groups: list) -> tuple[float, float, float, float]:
    """
    Welch's heteroscedastic one-way ANOVA (Welch, 1951). One group may be constant (zero
    variance); the test is then Welch's limit (oneway.welch_from_summaries).

    Returns (F, df1, df2, p_value).
    """
    arrs = [np.asarray(g, dtype=float) for g in groups]
    k = len(arrs)
    n = np.array([a.size for a in arrs], dtype=float)
    if k < 2 or np.any(n < 2):
        raise ValueError("Welch's ANOVA needs 2+ groups with 2+ rows each.")
    means = oneway.centred_means(arrs)
    variances = np.array([a.var(ddof=1) for a in arrs])
    if np.count_nonzero(variances <= 0) > 1:
        raise ValueError(
            "Welch's ANOVA is undefined when more than one group has zero variance."
        )
    res = oneway.welch_from_summaries(means, variances / n, n - 1.0)
    return res.f_stat, res.df1, res.df2, res.p_value


def eta_squared(groups: list) -> float:
    """Between-group sum of squares / total sum of squares (one-way)."""
    arrs = [np.asarray(g, dtype=float) for g in groups]
    pooled = np.concatenate(arrs)
    ss_total = ((pooled - pooled.mean()) ** 2).sum()
    n = np.array([a.size for a in arrs], dtype=float)
    means = oneway.centred_means(arrs)
    grand = float(np.sum(n * means) / n.sum())
    ss_between = float(np.sum(n * (means - grand) ** 2))
    return float(ss_between / ss_total) if ss_total > 0 else float("nan")


def _pairs(labels: list) -> list[tuple[int, int]]:
    """(i, j) index pairs with i < j; reported as labels[j] vs labels[i]."""
    return list(itertools.combinations(range(len(labels)), 2))


def tukey_hsd(
    labels: list, groups: list, alpha: float = 0.05
) -> list[PairwiseComparisonResult]:
    """
    Tukey's HSD (Tukey-Kramer for unequal n; Kramer 1956, Biometrics 12,
    307-310) on all pairs, using the pooled within-group variance.
    """
    arrs = [np.asarray(g, dtype=float) for g in groups]
    k = len(arrs)
    n = np.array([a.size for a in arrs], dtype=float)
    means = oneway.centred_means(arrs)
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
    means = oneway.centred_means(arrs)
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
    Kruskal-Wallis; two-sided p-values.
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


def welch_vs_control(
    labels: list, groups: list, control_label: str, alpha: float = 0.05,
) -> list[PairwiseComparisonResult]:
    """
    Welch t-test of each treatment's mean against the control's (each group its own variance,
    Welch-Satterthwaite df), Bonferroni-adjusted. ``statistic`` is t, positive when the
    treatment's mean is higher; ``mean_diff`` is mean(treatment) - mean(control).
    """
    labels = [str(lbl) for lbl in labels]
    control_label = str(control_label)
    if control_label not in labels:
        raise ValueError(f"control_label '{control_label}' is not one of the variants.")
    arrs = [np.asarray(g, dtype=float) for g in groups]
    c = labels.index(control_label)
    others = [i for i in range(len(labels)) if i != c]
    means = oneway.centred_means(arrs)
    results = []
    for i in others:
        a, b = arrs[c], arrs[i]
        res = oneway.welch_from_summaries(
            [means[c], means[i]],
            [a.var(ddof=1) / a.size, b.var(ddof=1) / b.size],
            [a.size - 1.0, b.size - 1.0],
        )
        t = math.copysign(math.sqrt(res.f_stat), means[i] - means[c])
        p_adj = float(min(res.p_value * len(others), 1.0))
        results.append(PairwiseComparisonResult(
            comparison=f"{labels[i]} vs {control_label}",
            group_a=labels[i], group_b=control_label,
            statistic=float(t), statistic_name="t",
            p_value=float(res.p_value), p_adj=p_adj, adjustment="bonferroni",
            is_significant=bool(p_adj < alpha),
            mean_diff=float(means[i] - means[c]),
        ))
    return results
