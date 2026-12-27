"""
Critical values and the moment-based planning core shared by the binomial
and continuous paths: relative MDE, sample size and power for a two-sample
test of means, and per-visitor moments compounded from per-transaction ones.
"""

from typing import Optional, Sequence

import numpy as np

from foe.stats.distributions import norm
from foe.stats.dunnett import dunnett_critical, dunnett_loadings
from foe.core.models import AlternativeHypothesis, Correction, VarianceScaling


def holm_bonferroni_correction(
    num_variants: int, alpha: float, alternative: AlternativeHypothesis
) -> float:
    """Critical z for multiple comparisons at the worst-case Holm step-down."""
    num_comparisons = num_variants - 1
    adjusted_alphas = alpha / np.arange(num_comparisons, 0, -1)

    if alternative == AlternativeHypothesis.TWO_SIDED:
        z_scores = norm.ppf(1 - adjusted_alphas / 2)
    else:
        z_scores = norm.ppf(1 - adjusted_alphas)

    return float(np.max(z_scores))


def get_z_alpha(
    num_variants: int,
    alpha: float,
    alternative: AlternativeHypothesis,
    allocation: Optional[Sequence[float]] = None,
    correction: Correction = Correction.DUNNETT,
) -> float:
    """
    Per-comparison critical z of the planned test.

    With two variants, the normal quantile. With more, the critical value of the correction the
    analysis applies across challengers:

    - ``Correction.DUNNETT`` (default): Dunnett's single-step critical value, as the fixed-horizon
      score test uses (roadmap C2.1; docs/dev/derivations/multiplicity.md). The correlation
      between comparisons comes from ``allocation``, each challenger's size relative to the
      control (None: equal arms).
    - ``Correction.BONFERRONI``: Bonferroni's α/k, as the continuous engine's comparisons use
      (``holm_bonferroni_correction``, the worst case of Holm's steps, is the same value).
    """
    if num_variants > 2:
        if correction == Correction.BONFERRONI:
            return holm_bonferroni_correction(num_variants, alpha, alternative)
        if correction != Correction.DUNNETT:
            raise ValueError(
                f"correction must be dunnett or bonferroni; got {Correction(correction).value!r}."
            )
        ratios = [1.0] * (num_variants - 1) if allocation is None else list(allocation)
        if len(ratios) == 1:
            ratios = ratios * (num_variants - 1)
        two_sided = alternative == AlternativeHypothesis.TWO_SIDED
        return dunnett_critical(dunnett_loadings(1.0, ratios), alpha, two_sided)

    if alternative in [AlternativeHypothesis.GREATER, AlternativeHypothesis.LESS]:
        return float(norm.ppf(1 - alpha))

    # TWO_SIDED
    return float(norm.ppf(1 - alpha / 2))


def relative_mde(
    mean: float,
    variance: float,
    n_per_variant: float,
    z_alpha: float,
    z_power: float,
    variance_scaling: VarianceScaling = VarianceScaling.EQUAL,
) -> Optional[float]:
    r"""
    Relative MDE (%) for a two-sample test of means with control variance
    `variance`; the exact inverse of ``calculate_fixed_sample_size_continuous``.

    EQUAL: both groups share `variance` \(\sigma^2\), so

    \[
    \mathrm{MDE} = \frac{(z_\alpha + z_{1-\beta})\sqrt{2\sigma^2 / n}}{\mu}
    \]

    CV_CONSTANT: the treatment variance is \(\sigma^2 (1 + m)^2\) and
    grows with the lift \(m\) being solved for. With
    \(K = (z_\alpha + z_{1-\beta})^2\) and \(r = K\sigma^2 / (\mu^2 n)\), the
    sample-size condition \(m^2 = r\,(1 + (1 + m)^2)\) has the positive root

    \[
    m = \frac{r + \sqrt{2r - r^2}}{1 - r}
    \]

    which needs \(r < 1\) (\(n > K \cdot \mathrm{CV}^2\)). Below that, no
    finite lift reaches the target power and None is returned.
    """
    if variance_scaling == VarianceScaling.CV_CONSTANT:
        r = (z_alpha + z_power) ** 2 * variance / (mean**2 * n_per_variant)
        if r >= 1:
            return None
        return float((r + np.sqrt(2 * r - r**2)) / (1 - r) * 100)
    se = np.sqrt(2 * variance / n_per_variant)
    return float((z_alpha + z_power) * se / mean * 100)


def _relative_mde_binomial(
    baseline_rate: float, n_per_variant: float, z_alpha: float, z_power: float
) -> float:
    """
    Relative MDE (%) for a binomial KPI under the unpooled Wald z-test (a
    normal approximation of ``run_synthesis``'s score test, roadmap C1.10):
    the lift whose required sample size
    ``(z_alpha + z_power)**2 * (p1*q1 + p2*q2) / delta**2`` equals
    `n_per_variant`, so it is the exact inverse of
    ``calculate_fixed_sample_size``.

    The treatment variance depends on the lift being solved for. With
    ``p2 = p + delta`` we have ``p2*q2 = p*q + delta*(1 - 2p) - delta**2``,
    so with ``K = (z_alpha + z_power)**2`` the condition is the quadratic

        (n + K) * delta**2 - K * (1 - 2p) * delta - 2 * K * p * q = 0

    whose positive root is the absolute MDE. That root stays below 1 - p
    (so p2 <= 1) whenever n > K * p / (1 - p).
    """
    p = baseline_rate
    n = n_per_variant
    k = (z_alpha + z_power) ** 2
    b = k * (1 - 2 * p)
    delta = (b + np.sqrt(b**2 + 8 * k * p * (1 - p) * (n + k))) / (2 * (n + k))
    return float(delta / p * 100)


def _sample_size_per_variant(
    mde_absolute: float,
    var_null_sum: float,
    var_alt_sum: float,
    z_alpha: float,
    z_power: float,
) -> int:
    """
    Per-variant n for a two-sample test:
        n = (z_alpha*sqrt(V0) + z_power*sqrt(V1))**2 / delta**2
    where V0 / V1 are the summed two-group variances under H0 / H1.
    """
    term1 = z_alpha * np.sqrt(var_null_sum)
    term2 = z_power * np.sqrt(var_alt_sum)
    return int(np.ceil(((term1 + term2) ** 2) / (mde_absolute ** 2)))


def _power_two_sample(
    delta: float,
    var_null_sum: float,
    var_alt_sum: float,
    n_per_variant: float,
    z_alpha: float,
    alternative: AlternativeHypothesis,
) -> float:
    """
    Exact two-sample z-test power. `z_alpha` is the already-tail-adjusted
    critical value (so TWO_SIDED passes the alpha/2 value).

    The public callers target the unpooled Wald test, so they
    pass the H1 summed variance for both `var_null_sum` and
    `var_alt_sum`; power then reduces to ``Phi(delta/SE1 - z_alpha)``
    (plus ``Phi(-delta/SE1 - z_alpha)`` when two-sided). Separate
    arguments are kept for a pooled-test variant.
    """
    se_null = np.sqrt(var_null_sum / n_per_variant)
    se_alt = np.sqrt(var_alt_sum / n_per_variant)
    if alternative == AlternativeHypothesis.TWO_SIDED:
        return float(
            norm.cdf((delta - z_alpha * se_null) / se_alt)
            + norm.cdf((-delta - z_alpha * se_null) / se_alt)
        )
    return float(norm.cdf((delta - z_alpha * se_null) / se_alt))


def compound_per_visitor_moments(
    txn_mean: float, txn_variance: float, conversion_rate: float
) -> tuple[float, float]:
    r"""
    Per-visitor mean and variance of a revenue-style metric, built from the
    per-transaction (buyer) distribution and the conversion rate \(p\):

    \[
    \begin{aligned}
    \text{mean} &= p\,m \\
    \text{var} &= p\,v + m^2 p(1 - p)
    \end{aligned}
    \]

    Lets a per-transaction sample (mean \(m\), variance \(v\)) plus a
    conversion rate describe the per-visitor metric, with \(n\) then counted
    in visitors.
    """
    p = conversion_rate
    mean_r = p * txn_mean
    var_r = p * txn_variance + (txn_mean ** 2) * p * (1 - p)
    return float(mean_r), float(var_r)


def per_visitor_moments(values) -> tuple[float, float]:
    """
    Per-visitor mean and sample variance (ddof=1) taken directly from raw
    per-visitor values, e.g. revenue per visitor with one entry per visitor.

    Pass every visitor in the analysis, including those with a value of 0
    (non-converters). Dropping the zeros turns the result into buyer-only
    moments, which understate the variance of a per-visitor metric and so
    the required sample size.

    The result can go straight into the continuous calculators as ``mean``
    and ``variance`` with ``unit=AnalysisUnit.PER_VISITOR``, n counted in
    visitors. It is the
    data-driven counterpart of ``compound_per_visitor_moments``, which
    rebuilds the same moments from buyer-only moments and a conversion rate.
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(
            f"values must be one-dimensional, got shape {arr.shape}."
        )
    if arr.size < 2:
        raise ValueError(
            "At least two per-visitor values are needed to estimate a variance."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            "values contains NaN or infinite entries. Fill visitors without "
            "a value with 0 rather than leaving them missing."
        )
    return float(arr.mean()), float(arr.var(ddof=1))


def _history_array(values) -> np.ndarray:
    """Validated one-dimensional float array of a metric's historical values."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"history must be one-dimensional, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            "history contains NaN or infinite entries. Fill visitors without "
            "a value with 0 rather than leaving them missing."
        )
    if np.unique(arr).size < 3:
        raise ValueError(
            "history needs at least three distinct values to estimate a skewness."
        )
    return arr


def _moment_skewness(arr: np.ndarray) -> float:
    """m3 / m2**1.5 with central moments over n (shifted by the mean first)."""
    centred = arr - arr.mean()
    m2 = float(np.mean(centred**2))
    m3 = float(np.mean(centred**3))
    return m3 / m2**1.5


def sample_skewness(values) -> float:
    r"""
    Sample skewness \(m_3 / m_2^{3/2}\) of a metric's historical values, with
    central moments over \(n\), as Gong et al. (2025) plug in.

    Pass the values in the unit the test uses: per visitor including the
    zeros, or per transaction. For a heavy-tailed metric the estimate is low
    until the history has drawn the tail, so a size planned from it is a lower
    bound. Raises ValueError for a history that is not one-dimensional, holds
    NaN or infinite values, or has fewer than three distinct values.
    """
    return _moment_skewness(_history_array(values))


def skewness_growth_ratio(values) -> Optional[float]:
    r"""
    \((\hat\gamma_{\text{all}} / \hat\gamma_{\text{first tenth}})^2\): the
    tail sample size planned from the whole history over the size planned
    from its first tenth (values in time order).

    Near 1 when the history has drawn the tail; well above 1 while the
    estimate is still growing. It varies a lot between histories (one
    history can look settled when it is not), so it informs and does not
    decide. None when the first tenth has fewer than three distinct values
    or a skewness of 0.
    """
    arr = _history_array(values)
    head = arr[: arr.size // 10]
    if np.unique(head).size < 3:
        return None
    head_skew = _moment_skewness(head)
    if head_skew == 0:
        return None
    return float((_moment_skewness(arr) / head_skew) ** 2)
