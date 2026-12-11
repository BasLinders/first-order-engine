"""
Test of means for the Gamma route, plus a Gamma goodness-of-fit check.

The Gamma route's likelihood-ratio test (gamma.fit_unit_model) compares whole
fitted distributions: each group gets its own shape and scale (and conversion
rate per visitor), so a group whose values are only more spread out, at the
same average, comes out significant. This module answers the question users
actually ask -- do the group *means* differ? -- with a Gamma GLM:

    per_transaction  log link, one mean per group, one shared dispersion phi.
                     Tested quantity: the group mean mu_g.
    per_visitor      two-part hurdle: Bernoulli conversion p_g times the
                     shared-dispersion Gamma GLM on the positive values.
                     Tested quantity: the mean per visitor p_g * mu_g.

With a group factor as the only predictor, the GLM's fitted mean of each group
is its sample mean whatever phi is, so everything is closed-form. phi is the
Pearson estimate sum(((x - mu_g) / mu_g)^2) / (N - G), as in R's
``glm(family = Gamma(link = "log"))`` and statsmodels' GLM. Unlike the MLE
shape, it stays consistent for the variance when the Gamma shape is wrong
(quasi-likelihood), which is exactly the case where the groups' shapes differ.

On the log scale, Var(log mu_g) = phi / n_pos_g and, per visitor, the
Bernoulli part adds Var(log p_g) = (1 - p_g) / (n_g p_g) (delta method; the
two parts are orthogonal in the likelihood, so the variances add). The global
test is the Wald test that all log-means are equal:

    W = sum_g w_g (b_g - b_bar)^2,  w_g = 1 / Var(b_g),  b_bar = sum w b / sum w,

referred to chi^2 with G - 1 degrees of freedom. For two groups W = z^2 with z
the Wald z of the GLM's group coefficient (statsmodels' summary).
"""

from dataclasses import dataclass

import math

import numpy as np

from foe.core.models import AnalysisUnit, PairwiseComparisonResult
from foe.stats import distributions as dist
from foe.stats.goodness_of_fit import ks_one_sample
from foe.stats.mle import gamma_mle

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
    dispersion: Pearson phi of the shared-dispersion Gamma GLM (1 / shape).
    """
    labels: list
    means: np.ndarray
    log_means: np.ndarray
    variances: np.ndarray
    dispersion: float


@dataclass(frozen=True)
class GammaMeansTest:
    statistic: float  # Wald chi^2
    df: int
    p_value: float
    fit: GammaMeansFit


def fit_gamma_means(labels, groups, unit: AnalysisUnit) -> GammaMeansFit:
    """
    Fit the shared-dispersion Gamma GLM (per visitor: with the Bernoulli
    conversion part) and return the per-group log-means and their variances.

    ``groups`` holds one array of KPI values per label; per visitor they
    include the zeros of non-converting visitors.

    Raises ValueError on negative values, or when a mean is not estimable:
    a group without positive values (log of a zero mean), no residual
    degrees of freedom, or zero dispersion (every group's positive values
    are constant).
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

    n_pos = np.array([p.size for p in positives], dtype=float)
    resid_df = n_pos.sum() - len(positives)
    if resid_df < 1:
        raise ValueError(
            "The Gamma means test needs more positive values than variants."
        )
    mu = np.array([p.mean() for p in positives])
    pearson = sum(float((((p - m) / m) ** 2).sum()) for p, m in zip(positives, mu))
    phi = pearson / resid_df
    if not phi > 0:
        raise ValueError(
            "Every variant's positive values are constant; the Gamma "
            "dispersion is zero."
        )

    variances = phi / n_pos
    means = mu
    if unit == AnalysisUnit.PER_VISITOR:
        n = np.array([a.size for a in arrs], dtype=float)
        p = n_pos / n
        means = p * mu
        variances = variances + (1.0 - p) / (n * p)

    return GammaMeansFit(
        labels=labels,
        means=means,
        log_means=np.log(means),
        variances=variances,
        dispersion=float(phi),
    )


def gamma_means_test(labels, groups, unit: AnalysisUnit) -> GammaMeansTest:
    """Global Wald test that every group has the same mean (see module docstring)."""
    fit = fit_gamma_means(labels, groups, unit)
    w = 1.0 / fit.variances
    b_bar = float((w * fit.log_means).sum() / w.sum())
    stat = float((w * (fit.log_means - b_bar) ** 2).sum())
    df = len(fit.labels) - 1
    p_value = float(dist.chi2.sf(stat, df=df))
    return GammaMeansTest(statistic=stat, df=df, p_value=p_value, fit=fit)


def gamma_means_posthoc(
    fit: GammaMeansFit, control_label: str, alpha: float = 0.05,
) -> list[PairwiseComparisonResult]:
    """
    Pairwise Wald z-tests of each treatment's mean against the control's,
    Bonferroni-adjusted. phi is the one pooled over all groups, as in the
    GLM. ``statistic`` is z (positive when the treatment's mean is higher)
    and ``mean_diff`` is mean(treatment) - mean(control) on the KPI's scale.
    """
    control_label = str(control_label)
    if control_label not in fit.labels:
        raise ValueError(f"control_label '{control_label}' is not one of the variants.")
    c = fit.labels.index(control_label)
    others = [i for i, lbl in enumerate(fit.labels) if i != c]
    results = []
    for i in others:
        z = float(
            (fit.log_means[i] - fit.log_means[c])
            / math.sqrt(fit.variances[i] + fit.variances[c])
        )
        p_val = float(min(2.0 * dist.norm.sf(abs(z)), 1.0))
        p_adj = float(min(p_val * len(others), 1.0))
        results.append(PairwiseComparisonResult(
            comparison=f"{fit.labels[i]} vs {control_label}",
            group_a=fit.labels[i], group_b=control_label,
            statistic=z, statistic_name="z",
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
