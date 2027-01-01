"""
Lognormal test of means: the heuristic route's test for non-normal data whose positive values
look lognormal (roadmap C1.11; docs/dev/derivations/continuous-means.md).

On heavy-tailed data a test that uses the sample alone cannot hold its level when the tail has
not been sampled (Bahadur and Savage 1956); a model of the tail can. For lognormal values the
generalized variable of Krishnamoorthy and Mathew (2003, eq. (2.5)) for the log of a group's mean,
eta = mu + sigma^2 / 2 of the log values, is

    T = ybar - (Z / (U / sqrt(k - 1))) * s / sqrt(k) + s^2 / (2 U^2 / (k - 1)),

with ybar and s^2 the mean and variance of the k log values, Z ~ N(0, 1) and U^2 ~ chi^2(k - 1)
independent. Per visitor the mean is p * E(X) with p the share of visitors who buy (k of n); its
log adds a normal draw for log p, log p_hat - Z' sqrt((1 - p_hat) / (n p_hat)) (delta method; this
note's construction, not the paper's).

Two groups: the equal-tailed generalized p-value 2 min(P(D <= 0), P(D >= 0)) of D = T_1 - T_0
(Krishnamoorthy and Mathew, section 3). More groups: the differences D_g = T_g - T_ref against one
group form a cloud of draws; the p-value is the share of draws at least as far from the cloud's
centre as the null point 0 (Mahalanobis distance). The metric is the large-sample covariance of
the differences of the log-means, from each group's variance s^2 / k + s^4 / (2 (k - 1)) (delta
method: ybar and s^2 independent, Var(s^2) = 2 sigma^4 / (k - 1); per visitor plus the variance
of log p): the draws' own covariance estimates it for large groups, but with few values the
s^2 / (2 U) term has heavy tails (no fourth moment below 10 values), and a metric estimated from
the draws then changes from one seed to another. The p-value does not depend on which group is
the reference. The draws use a fixed seed, so the same data give the same
answer; with DRAWS draws the Monte Carlo error of a p-value near 0.05 is about 0.0007. Each group
draws from its own stream, keyed to its values (``group_streams``), so renaming or reordering the
groups, or shuffling rows, changes no draw (roadmap C1.4).
"""

import hashlib
from dataclasses import dataclass

import numpy as np

from foe.core.models import AnalysisUnit, MeanComparison, PairwiseComparisonResult

DRAWS = 100_000
SEED = 20261215
# The check on the log values (D'Agostino's K^2) needs its skewness part, defined from 8 values.
# Requiring 20 (where its kurtosis part is most accurate) sends small arms to Welch's test, the
# case where Welch errs most (calibration: 24% instead of 8% at 50 : 12 rows).
CHECK_MIN_N = 8
# Level of the check over all groups. Each group is tested at the Sidak level
# 1 - (1 - CHECK_ALPHA) ** (1 / groups): the groups are independent, so on lognormal data some
# group rejects with probability CHECK_ALPHA whatever the number of groups. At 5% per group a
# rejection grows with the groups (about 19% with four), and the data sets it sends to Welch's
# test are those with an extreme draw, where Welch's test errs most.
CHECK_ALPHA = 0.05


def check_level(groups: int) -> float:
    """Per-group level of the lognormality check (Sidak), for ``groups`` groups."""
    return 1.0 - (1.0 - CHECK_ALPHA) ** (1.0 / groups)


TEST_NAME = "Lognormal test of means"


@dataclass(frozen=True)
class LognormalMeansTest:
    labels: list
    log_means: np.ndarray  # plug-in estimate of log E(X) (per visitor: of log p E(X))
    means: np.ndarray  # exp(log_means)
    statistic: float  # squared Mahalanobis distance of the null point from the centre
    # large-sample variance of each log-mean estimate (the metric)
    variances: np.ndarray
    p_value: float
    draws: np.ndarray  # (groups, DRAWS) generalized variables of the log-means


def group_streams(arrs) -> list:
    """
    One generator per group, seeded from SEED and the group's own values (roadmap C1.4,
    docs/dev/design/property-tests.md section 5): the SHA-256 of the values as float64, sorted,
    as four 32-bit integers, then k, the number of earlier groups with the same values. A group
    draws the same values wherever it stands and whatever its label; groups with the same values
    still draw independently.
    """
    return keyed_streams([np.sort(np.asarray(a, dtype="<f8")).tobytes() for a in arrs])


def keyed_streams(keys) -> list:
    """group_streams' generators from each group's key (bytes): the values' bytes there, an arm's
    statistics where only sums are known (``foe.continuous.mean_test``)."""
    seen: dict = {}
    out = []
    for key in keys:
        digest = hashlib.sha256(key).digest()
        words = [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4)]
        k = seen.get(digest, 0)
        seen[digest] = k + 1
        out.append(np.random.default_rng(np.random.SeedSequence([SEED, *words, k])))
    return out


def _draws(rng, x, unit: AnalysisUnit) -> tuple[float, float, np.ndarray]:
    logs = np.log(x[x > 0])
    n = x.size if unit == AnalysisUnit.PER_VISITOR else None
    return generalized_draws(rng, logs.size, float(logs.mean()), float(logs.var(ddof=1)), n)


def generalized_draws(
    rng, k: int, ybar: float, s2: float, n: int | None,
) -> tuple[float, float, np.ndarray]:
    """
    One group's plug-in log-mean, its large-sample variance and DRAWS generalized variables, from
    the number, mean and variance (divisor k - 1) of its log values. n: its visitors, for the mean
    per visitor; None for the mean of the values themselves.
    """
    z = rng.standard_normal(DRAWS)
    u2 = rng.chisquare(k - 1, DRAWS) / (k - 1)
    t = ybar - z / np.sqrt(u2) * np.sqrt(s2 / k) + 0.5 * s2 / u2
    estimate = ybar + 0.5 * s2
    variance = s2 / k + s2 * s2 / (2.0 * (k - 1))
    if n is not None:
        p = k / n
        var_p = (1.0 - p) / (n * p)
        z_p = rng.standard_normal(DRAWS)
        t = t + np.log(p) - z_p * np.sqrt(var_p)
        estimate += np.log(p)
        variance += var_p
    return estimate, variance, t


def lognormal_means_test(labels, groups, unit: AnalysisUnit) -> LognormalMeansTest:
    """Generalized test that every group has the same mean (see module docstring)."""
    labels = [str(lbl) for lbl in labels]
    arrs = [np.asarray(g, dtype=float) for g in groups]
    arrs = [a[~np.isnan(a)] for a in arrs]
    if len(arrs) < 2:
        raise ValueError("The lognormal test of means needs 2+ groups.")
    for lbl, a in zip(labels, arrs):
        if np.any(a < 0) or np.count_nonzero(a > 0) < 2:
            raise ValueError(
                f"Variant '{lbl}' needs at least two positive values and no negative values."
            )
    est, variances, draws = zip(*(
        _draws(rng, a, unit) for rng, a in zip(group_streams(arrs), arrs)
    ))
    draws = np.vstack(draws)
    log_means = np.array(est)
    variances = np.array(variances)
    d = (draws[1:] - draws[0]).T  # (DRAWS, groups - 1)
    centre = d.mean(axis=0)
    if d.shape[1] == 1:
        below = float(np.mean(d[:, 0] <= 0.0))
        above = float(np.mean(d[:, 0] >= 0.0))
        p_value = min(2.0 * min(below, above), 1.0)
        statistic = float(centre[0] ** 2 / (variances[0] + variances[1]))
    else:
        # Independent groups: Cov(b_g - b_0, b_h - b_0) = v_0 + v_g [g = h].
        inv = np.linalg.inv(np.diag(variances[1:]) + variances[0])
        x = d - centre
        q = np.einsum("ij,jk,ik->i", x, inv, x)
        statistic = float(centre @ inv @ centre)
        p_value = float(np.mean(q >= statistic))
    return LognormalMeansTest(
        labels=labels, log_means=log_means, means=np.exp(log_means),
        statistic=statistic, p_value=float(p_value), variances=variances, draws=draws,
    )


def lognormal_vs_control(
    test: LognormalMeansTest, control_label: str, alpha: float = 0.05,
) -> list[PairwiseComparisonResult]:
    """
    Each treatment's mean against the control's from the same draws: the equal-tailed
    generalized p-value, Bonferroni-adjusted; ``mean_diff`` is the difference of the estimated
    means, and ``ci_low`` / ``ci_high`` its equal-tailed interval at the Bonferroni level
    (1 - alpha / comparisons), the percentiles of exp(T_treatment) - exp(T_control).
    ``statistic`` is the estimated log of the ratio of the means.
    """
    control_label = str(control_label)
    if control_label not in test.labels:
        raise ValueError(f"control_label '{control_label}' is not one of the variants.")
    c = test.labels.index(control_label)
    others = [i for i in range(len(test.labels)) if i != c]
    level = alpha / len(others)
    results = []
    for i in others:
        d = test.draws[i] - test.draws[c]
        p_val = float(min(2.0 * min(np.mean(d <= 0.0), np.mean(d >= 0.0)), 1.0))
        p_adj = float(min(p_val * len(others), 1.0))
        diff = np.exp(test.draws[i]) - np.exp(test.draws[c])
        lo, hi = np.quantile(diff, [level / 2.0, 1.0 - level / 2.0])
        results.append(PairwiseComparisonResult(
            comparison=f"{test.labels[i]} vs {control_label}",
            group_a=test.labels[i], group_b=control_label,
            statistic=float(test.log_means[i] - test.log_means[c]),
            statistic_name="log_ratio",
            p_value=p_val, p_adj=p_adj, adjustment="bonferroni",
            is_significant=bool(p_adj < alpha),
            mean_diff=float(test.means[i] - test.means[c]),
            ci_low=float(lo), ci_high=float(hi),
        ))
    return results


def lognormal_mean_comparisons(
    test: LognormalMeansTest, control_label: str, alpha: float = 0.05,
) -> list[MeanComparison]:
    """
    Each challenger against the control from the test's draws: the estimated means, their
    difference and ratio, and equal-tailed intervals at 1 - alpha per comparison (percentiles of
    exp(T_variant) - exp(T_control) and of exp(T_variant - T_control)). ``p_value`` is the pair's
    equal-tailed generalized p-value, unadjusted (two variants: the test's own).
    """
    control_label = str(control_label)
    if control_label not in test.labels:
        raise ValueError(f"control_label '{control_label}' is not one of the variants.")
    c = test.labels.index(control_label)
    q = [alpha / 2.0, 1.0 - alpha / 2.0]
    out = []
    for i, lbl in enumerate(test.labels):
        if i == c:
            continue
        d = test.draws[i] - test.draws[c]
        p_val = float(min(2.0 * min(np.mean(d <= 0.0), np.mean(d >= 0.0)), 1.0))
        diff = np.exp(test.draws[i]) - np.exp(test.draws[c])
        ratio = np.exp(d)
        d_lo, d_hi = np.quantile(diff, q)
        r_lo, r_hi = np.quantile(ratio, q)
        out.append(MeanComparison(
            variant=lbl, control=control_label, method="lognormal",
            confidence_level=1.0 - alpha,
            mean_variant=float(test.means[i]), mean_control=float(test.means[c]),
            mean_diff=float(test.means[i] - test.means[c]),
            ci_low=float(d_lo), ci_high=float(d_hi),
            ratio=float(test.means[i] / test.means[c]),
            ratio_ci_low=float(r_lo), ratio_ci_high=float(r_hi), p_value=p_val,
        ))
    return out
