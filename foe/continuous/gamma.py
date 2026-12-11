"""Gamma and two-part hurdle likelihood fitting, and the Gamma LRT post-hoc."""

import pandas as pd
import numpy as np

from foe.stats import distributions as dist
from foe.stats import mle
from foe.core.models import (
    AnalysisUnit,
    PairwiseComparisonResult,
)
from foe.continuous.posthoc import _lrt_posthoc_result


def neg_log_likelihood(params, data):
    """Negative log-likelihood function for the Gamma distribution."""
    k, theta = params
    if k <= 0 or theta <= 0:
        return np.inf
    return -np.sum(dist.gamma.logpdf(data, a=k, scale=theta))


def fit_gamma(data) -> tuple[float, float, float]:
    r"""
    Fits a two-parameter Gamma (shape \(k\), scale \(\theta\)) by exact MLE.
    Returns (k, theta, log_likelihood).

    The MLE of \(\theta\) given \(k\) is \(\bar{x} / k\). Substituting it into
    the score equation for \(k\) leaves the one-dimensional profile equation

    \[
    \log k - \operatorname{digamma}(k) = \log \bar{x} - \overline{\log x} =: s,
    \]

    whose left side falls strictly from \(+\infty\) to 0, so it has exactly
    one root for any \(s > 0\) (\(s > 0\) holds whenever the data are not all
    equal).
    It is solved with Brent's method to machine precision, starting from
    Minka's (2002) closed-form approximation. A general-purpose 2-D
    optimiser stops short of the maximum on a sizeable share of samples,
    which shifts likelihood-ratio p-values. Implemented in
    foe.stats.mle.gamma_mle.

    Missing values are dropped. Raises ValueError if fewer than two
    values remain, any value is <= 0, or all values are equal.
    """
    return mle.gamma_mle(data)


def fit_unit_model(data, unit: AnalysisUnit) -> tuple[float, int]:
    """
    Fit the likelihood model for the chosen unit and return
    (log_likelihood, num_parameters).

    per_transaction -> a single two-parameter Gamma on the positive values
                       (2 params: k, theta).
    per_visitor     -> a two-part hurdle that *accepts zeros*: a Bernoulli on
                       P(value > 0) plus a Gamma on the positive values. The
                       log-likelihoods add; parameters are (p, k, theta) = 3.
    """
    arr = pd.Series(data).dropna().to_numpy(dtype=float)

    if unit == AnalysisUnit.PER_VISITOR:
        n = arr.size
        positives = arr[arr > 0]
        n_pos = positives.size
        if n == 0:
            return float("nan"), 3

        # Bernoulli (conversion) part at its MLE p = n_pos / n.
        p = n_pos / n
        if 0.0 < p < 1.0:
            ll_bern = n_pos * np.log(p) + (n - n_pos) * np.log(1.0 - p)
        else:
            # p == 0 (no buyers) or p == 1 (no zeros): Bernoulli LL is 0 at the MLE.
            ll_bern = 0.0

        # Gamma (spend among buyers) part.
        if n_pos >= 2 and np.var(positives) > 0:
            _, _, ll_gamma = fit_gamma(positives)
        else:
            ll_gamma = 0.0

        return float(ll_bern + ll_gamma), 3

    # per_transaction
    positives = arr[arr > 0]
    if positives.size < 2 or np.var(positives) == 0:
        return float("nan"), 2
    _, _, ll_gamma = fit_gamma(positives)
    return float(ll_gamma), 2


def run_gamma_posthoc(
    df: pd.DataFrame,
    kpi: str,
    group_col: str,
    control_label: str,
    unit: AnalysisUnit = AnalysisUnit.PER_TRANSACTION,
    alpha: float = 0.05,
) -> list[PairwiseComparisonResult]:
    """Pairwise LRTs of each treatment against the control, Bonferroni-adjusted.

    Uses the same unit-appropriate model as the Gamma route's distribution
    test (the LRT on whole fitted distributions), so the pairwise
    degrees of freedom equal the per-group parameter count (2 for a Gamma,
    3 for the two-part hurdle).
    """
    variants = [v for v in df[group_col].unique() if v != control_label]
    num_comparisons = len(variants)
    posthoc_results: list[PairwiseComparisonResult] = []

    for variant in variants:
        pair_df = df[df[group_col].isin([control_label, variant])]

        # Null: a single model for both groups combined.
        null_ll, n_params = fit_unit_model(
            pair_df[kpi], unit
        )
        # Alternative: separate models per group.
        ctrl = pair_df[pair_df[group_col] == control_label][kpi]
        var = pair_df[pair_df[group_col] == variant][kpi]
        ll_ctrl, _ = fit_unit_model(ctrl, unit)
        ll_var, _ = fit_unit_model(var, unit)
        alt_ll = ll_ctrl + ll_var

        if np.isnan(null_ll) or np.isnan(alt_ll):
            lrt_stat = 0.0
            p_val = 1.0
        else:
            # df = params(Alt) - params(Null) = 2*n_params - n_params = n_params.
            lrt_stat = max(2.0 * (alt_ll - null_ll), 0.0)
            p_val = float(dist.chi2.sf(lrt_stat, df=n_params))

        posthoc_results.append(
            _lrt_posthoc_result(
                variant, control_label, lrt_stat, p_val, num_comparisons, alpha
            )
        )

    return posthoc_results
