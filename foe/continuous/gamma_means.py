"""
Test of means for the Gamma route, plus a Gamma goodness-of-fit check.

The Gamma route's likelihood-ratio test (gamma.fit_unit_model) compares whole
fitted distributions: each group gets its own shape and scale (and conversion
rate per visitor), so a group whose values are only more spread out, at the
same average, comes out significant. This module answers the question users
actually ask -- do the group *means* differ? -- on the log scale of a Gamma
GLM with a log link:

    per_transaction  one mean per group, one dispersion phi_g per group.
                     Tested quantity: the group mean mu_g.
    per_visitor      two-part hurdle: Bernoulli conversion p_g times the
                     Gamma part on the positive values.
                     Tested quantity: the mean per visitor p_g * mu_g.

With a group factor as the only predictor, the GLM's fitted mean of each group
is its sample mean whatever the dispersion is, so everything is closed-form.
Each group's dispersion is the Pearson estimate from its own positive values,
phi_g = sum(((x - mu_g) / mu_g)^2) / (n_pos_g - 1) (McCullagh & Nelder 1989,
*Generalized Linear Models*, 2nd ed.): the squared coefficient of variation.
It stays consistent for the variance when the Gamma shape is wrong
(quasi-likelihood). It is not pooled over groups: a pooled phi understates the
variance of the group with the wider spread by a factor that does not shrink
with the sample, so the test rejects far too often in one direction and far
too rarely in the other (roadmap C1.11; docs/dev/derivations/continuous-means.md).

On the log scale, Var(log mu_g) = phi_g / n_pos_g and, per visitor, the
Bernoulli part adds Var(log p_g) = (1 - p_g) / (n_g p_g) (delta method; the
two parts are orthogonal in the likelihood, so the variances add). The global
test is Welch's (1951) test on the log-means b_g with these variances
(foe.stats.oneway.welch_from_summaries): F with G - 1 and Welch's degrees of
freedom, where group g's variance has n_pos_g - 1 df per transaction and, per
visitor, the Welch-Satterthwaite df of its two terms,

    d_g = V_g^2 / [ (phi_g / n_pos_g)^2 / (n_pos_g - 1) + Var(log p_g)^2 / (n_g - 1) ].

For two groups F = t^2 with t the difference of the log-means over its
standard error.
"""

from dataclasses import dataclass

import math

import numpy as np

from foe.core.models import AnalysisUnit, PairwiseComparisonResult
from foe.stats import distributions as dist
from foe.stats.goodness_of_fit import ks_one_sample
from foe.stats.mle import gamma_mle
from foe.stats.oneway import welch_from_summaries

# Smallest number of positive values per variant for the goodness-of-fit check.
GOF_MIN_N = 20


@dataclass(frozen=True)
class GammaMeansFit:
    """
    labels:     group labels, in the order given.
    means:      fitted mean per group (per visitor: p_g * mu_g), which equals
                the group's sample mean.
    log_means:  log(means).
    variances:  Var(log mean) per group.
    dispersion: Pearson phi_g of each group's positive values (1 / shape),
                in group order.
    dfs:        degrees of freedom of each group's variance.
    """
    labels: list
    means: np.ndarray
    log_means: np.ndarray
    variances: np.ndarray
    dispersion: np.ndarray
    dfs: np.ndarray


@dataclass(frozen=True)
class GammaMeansTest:
    statistic: float  # Welch's F
    df: int  # numerator df, groups - 1
    df_denominator: float  # Welch's denominator df
    p_value: float
    fit: GammaMeansFit


def fit_gamma_means(labels, groups, unit: AnalysisUnit) -> GammaMeansFit:
    """
    Per-group log-means of the Gamma GLM (per visitor: with the Bernoulli
    conversion part), their variances with a dispersion per group, and the
    degrees of freedom of each variance.

    ``groups`` holds one array of KPI values per label; per visitor they
    include the zeros of non-converting visitors.

    Raises ValueError on negative values, or when a mean or its variance is
    not estimable: a group with fewer than two positive values, or a group
    whose log-mean has zero variance (constant positive values and, per
    visitor, every visitor converted).
    """
    labels = [str(lbl) for lbl in labels]
    arrs = [np.asarray(g, dtype=float) for g in groups]
    arrs = [a[~np.isnan(a)] for a in arrs]
    if np.any([np.any(a < 0) for a in arrs]):
        raise ValueError("The Gamma means test needs non-negative values.")
    positives = [a[a > 0] for a in arrs]
    for lbl, pos in zip(labels, positives):
        if pos.size == 0:
            raise ValueError(
                f"Variant '{lbl}' has no positive values, so its mean on the "
                "log scale is undefined."
            )
        if pos.size < 2:
            raise ValueError(
                f"Variant '{lbl}' has one positive value; its own dispersion "
                "needs at least two."
            )

    n_pos = np.array([p.size for p in positives], dtype=float)
    mu = np.array([p.mean() for p in positives])
    phi = np.array([
        float((((p - m) / m) ** 2).sum()) / (p.size - 1) for p, m in zip(positives, mu)
    ])
    var_mu = phi / n_pos
    variances = var_mu
    dfs = n_pos - 1.0
    means = mu
    if unit == AnalysisUnit.PER_VISITOR:
        n = np.array([a.size for a in arrs], dtype=float)
        p = n_pos / n
        means = p * mu
        var_p = (1.0 - p) / (n * p)
        variances = var_mu + var_p
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = var_mu ** 2 / (n_pos - 1.0) + np.where(n > 1,
                                   var_p ** 2 / (n - 1.0), 0.0)
            dfs = np.where(denom > 0, variances ** 2 / denom, np.inf)
    for lbl, v in zip(labels, variances):
        if not v > 0:
            raise ValueError(
                f"Variant '{lbl}' has a log-mean with zero variance (its "
                "positive values are constant); the test of means needs a "
                "spread in every variant."
            )

    return GammaMeansFit(
        labels=labels,
        means=means,
        log_means=np.log(means),
        variances=variances,
        dispersion=phi,
        dfs=dfs,
    )


def gamma_means_test(labels, groups, unit: AnalysisUnit) -> GammaMeansTest:
    """Global Welch test that every group has the same mean (see module docstring)."""
    fit = fit_gamma_means(labels, groups, unit)
    res = welch_from_summaries(fit.log_means, fit.variances, fit.dfs)
    return GammaMeansTest(
        statistic=res.f_stat, df=len(fit.labels) - 1, df_denominator=res.df2,
        p_value=res.p_value, fit=fit,
    )


def gamma_means_posthoc(
    fit: GammaMeansFit, control_label: str, alpha: float = 0.05,
) -> list[PairwiseComparisonResult]:
    """
    Pairwise Welch t-tests of each treatment's log-mean against the
    control's, each group with its own variance and the Welch-Satterthwaite
    df, Bonferroni-adjusted. ``statistic`` is t (positive when the
    treatment's mean is higher) and ``mean_diff`` is mean(treatment) -
    mean(control) on the KPI's scale.
    """
    control_label = str(control_label)
    if control_label not in fit.labels:
        raise ValueError(f"control_label '{control_label}' is not one of the variants.")
    c = fit.labels.index(control_label)
    others = [i for i, lbl in enumerate(fit.labels) if i != c]
    results = []
    for i in others:
        res = welch_from_summaries(
            [fit.log_means[c], fit.log_means[i]],
            [fit.variances[c], fit.variances[i]],
            [fit.dfs[c], fit.dfs[i]],
        )
        t = math.copysign(math.sqrt(res.f_stat), fit.log_means[i] - fit.log_means[c])
        p_val = float(min(res.p_value, 1.0))
        p_adj = float(min(p_val * len(others), 1.0))
        results.append(PairwiseComparisonResult(
            comparison=f"{fit.labels[i]} vs {control_label}",
            group_a=fit.labels[i], group_b=control_label,
            statistic=float(t), statistic_name="t",
            p_value=p_val, p_adj=p_adj, adjustment="bonferroni",
            is_significant=bool(p_adj < alpha),
            mean_diff=float(fit.means[i] - fit.means[c]),
        ))
    return results


def gamma_goodness_of_fit(labels, groups, min_n: int = GOF_MIN_N) -> dict:
    """
    Kolmogorov-Smirnov test of each group's positive values against the
    Gamma fitted to them by MLE. Returns {label: p_value} for the groups
    with at least ``min_n`` positive values that a Gamma can be fit to.

    The p-value is the asymptotic Kolmogorov one. With the parameters
    estimated from the same data it is conservative (too large), so a small
    p-value is real evidence of a poor fit.
    """
    out = {}
    for lbl, g in zip(labels, groups):
        x = np.asarray(g, dtype=float)
        x = x[x > 0]
        if x.size < min_n:
            continue
        try:
            k, theta, _ = gamma_mle(x)
        except ValueError:
            continue
        _, p_value = ks_one_sample(
            x, lambda v, k=k, theta=theta: dist.gamma.cdf(v, a=k, scale=theta)
        )
        out[str(lbl)] = p_value
    return out
