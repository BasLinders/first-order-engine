"""Negative Binomial (NB2) fitting for discrete count KPIs, its LRT and post-hoc."""

import pandas as pd
import numpy as np

from foe.stats import distributions as dist
from foe.stats import mle
from foe.core.models import PairwiseComparisonResult
from foe.continuous._types import NB_ALPHA_LOWER_BOUND, NegBinFitResult
from foe.continuous.posthoc import _lrt_posthoc_result


def is_count_kpi(
    series, max_unique_for_check: int = 50, max_unique_ratio: float = 0.05,
) -> bool:
    """
    Heuristic gate: True if every non-null value is a non-negative integer
    (or integer-valued float, e.g. 3.0) AND the cardinality looks like a
    genuine count rather than a continuous KPI that happens to have round
    values (e.g. revenue rounded to whole currency units).

    Both thresholds are parameters (rather than hardcoded) because what
    "looks like a count" varies by business context -- a KPI with 40
    distinct values might be a clear count metric for a low-volume B2B
    funnel, or a coincidentally-round continuous KPI for a high-volume
    consumer funnel. Callers should surface both as configurable settings
    rather than relying on one global default.

    Args:
        max_unique_for_check: absolute cap on distinct values to still
            call it a count metric.
        max_unique_ratio: distinct-values-to-row-count ratio below which
            the KPI is still treated as a count metric even if it exceeds
            max_unique_for_check (relevant for large datasets where a
            genuine count metric can have many distinct values in
            absolute terms while still being a tiny fraction of rows).
    """
    s = pd.Series(series).dropna()
    if s.empty:
        return False
    if (s < 0).any():
        return False
    if not np.allclose(s, np.round(s)):
        return False
    n_unique = s.nunique()
    return n_unique <= max_unique_for_check or (n_unique / len(s)) < max_unique_ratio


def fit_negbin(data, exog: np.ndarray | None = None) -> tuple[float, float, NegBinFitResult]:
    """
    Fits a Negative Binomial (NB2) model by exact MLE. If exog is None,
    fits an intercept-only model. Returns (log_likelihood, alpha, result),
    where result.params holds the exog coefficients followed by alpha.

    exog must be a one-way design: one coefficient per distinct design
    row (e.g. an intercept plus one dummy per group), which is every
    design FOE fits. The group means are then the sample means and only
    alpha is optimised (foe.stats.mle.nb2_oneway). Other designs raise
    ValueError rather than being fit as something else. data must be
    non-negative integer counts.

    alpha is exactly 0.0 when the counts are not overdispersed (the
    Poisson boundary).
    """
    arr = np.asarray(data, dtype=float)
    if exog is None:
        exog = np.ones((arr.size, 1))
    exog = np.asarray(exog, dtype=float)
    if exog.ndim != 2 or exog.shape[0] != arr.size:
        raise ValueError("exog must be 2-D with one row per observation.")
    rows, row_of_obs = np.unique(exog, axis=0, return_inverse=True)
    row_of_obs = row_of_obs.ravel()
    if rows.shape[0] != exog.shape[1] or np.linalg.matrix_rank(rows) != rows.shape[0]:
        raise ValueError(
            "fit_negbin supports one-way designs only: one coefficient per "
            "distinct design row, e.g. an intercept plus one dummy per group."
        )
    fit = mle.nb2_oneway(arr, row_of_obs)
    mean_by_row = np.empty(rows.shape[0])
    mean_by_row[np.asarray(fit.labels, dtype=int)] = fit.group_means
    with np.errstate(divide="ignore", invalid="ignore"):
        coefs = np.linalg.solve(rows, np.log(mean_by_row))
    result = NegBinFitResult(
        params=np.append(coefs, fit.alpha), llf=fit.log_lik,
        alpha=fit.alpha, group_means=mean_by_row,
    )
    return fit.log_lik, fit.alpha, result


def _run_negbin_lrt(work: pd.DataFrame, kpi: str, group_col: str) -> tuple[float, float, float]:
    """
    Likelihood Ratio Test comparing a Null NB2 model (single mean, shared
    across all variants) against an Alternative model (separate mean per
    variant, shared dispersion). Returns (p_value, lr_stat, alpha_estimate).

    Group labels are coerced to str so a Categorical dtype carrying unused
    categories can't add groups for variants that aren't present in `work`.

    A variant with only zero counts has fitted mean 0 (log-mean -inf). Its
    log-likelihood contribution is still finite (0), and under H0 the
    shared mean is an interior point, so the LR statistic and its
    chi-squared reference remain valid: such a variant is tested normally
    and, against non-zero arms, is typically significant. Only an all-zero
    sample (no information about any mean or alpha) raises ValueError,
    which callers treat as unfittable (p = 1.0 with a warning).

    Point of interest (changed in the native rewrite, dependency-reduction
    step 4, a deliberate methodology decision): in the earlier
    optimiser-based fit, identification was inferred from whether standard errors could be
    computed. An all-zero variant was meant to be unfittable, but whether
    it raised depended on the optimiser, so some such datasets reported
    p = 1 and others a p-value; and sparse, non-separated data sometimes
    stopped with a singular Hessian and was falsely reported as "could not
    be fit". Now an all-zero variant is always tested, and only an
    all-zero sample is unfittable.
    """
    data = work[kpi].to_numpy(dtype=float)
    labels = work[group_col].astype(str).to_numpy()

    null = mle.nb2_oneway(data)
    alt = mle.nb2_oneway(data, labels)
    if not null.group_totals[0] > 0:
        raise ValueError(
            "Negative Binomial model is not identified: every count is zero."
        )

    # alpha at or below the bound adds a negligible share of variance for
    # count KPIs; report it as the Poisson limit it stands for.
    alpha_alt = 0.0 if alt.alpha <= NB_ALPHA_LOWER_BOUND else alt.alpha

    df_diff = len(alt.labels) - 1
    if df_diff <= 0:
        return 1.0, 0.0, float(alpha_alt)

    lr_stat = max(2.0 * (alt.log_lik - null.log_lik), 0.0)
    p_value = float(dist.chi2.sf(lr_stat, df=df_diff))
    return p_value, float(lr_stat), float(alpha_alt)


def run_negbin_posthoc(
    df: pd.DataFrame,
    kpi: str,
    group_col: str,
    control_label: str,
    alpha: float = 0.05,
) -> list[PairwiseComparisonResult]:
    """Pairwise Negative Binomial LRTs of each treatment against the control, Bonferroni-adjusted."""
    variants = [v for v in df[group_col].unique() if v != control_label]
    num_comparisons = len(variants)
    posthoc_results: list[PairwiseComparisonResult] = []

    for variant in variants:
        pair_df = df[df[group_col].isin([control_label, variant])]
        try:
            p_val, lrt_stat, _ = _run_negbin_lrt(pair_df, kpi, group_col)
        except Exception:
            lrt_stat, p_val = 0.0, 1.0

        posthoc_results.append(
            _lrt_posthoc_result(
                variant, control_label, lrt_stat, p_val, num_comparisons, alpha
            )
        )

    return posthoc_results
