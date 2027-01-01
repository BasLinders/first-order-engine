"""
Goodness-of-fit tests.

ks_one_sample     One-sample Kolmogorov-Smirnov test against a continuous CDF,
                  with the p-value from the asymptotic Kolmogorov
                  distribution of sqrt(n) D.
dagostino_k2      D'Agostino and Pearson's omnibus test of normality from the
                  sample size, skewness and kurtosis alone, so that summed
                  power sums can be tested as rows are.
detectable_loss   The smallest share of one arm's units whose loss the chi-square
                  test of the arms' sizes finds with a given power.
"""

import math
from typing import Optional, Sequence

import numpy as np
from scipy.special import chndtrinc, kolmogorov

from foe.stats.distributions import chi2


def ks_one_sample(x, cdf) -> tuple[float, float]:
    """
    Returns (D, p_value) for the sample ``x`` against the callable ``cdf``.

    D = sup |F_n(x) - F(x)|, and p = P(K > sqrt(n) D) under the asymptotic
    Kolmogorov distribution, which is accurate for n of a few dozen and up.
    When the CDF's parameters were estimated from ``x`` itself the p-value
    is conservative (too large). Missing values are dropped.
    """
    x = np.asarray(x, dtype=float)
    x = np.sort(x[~np.isnan(x)])
    n = x.size
    if n == 0:
        raise ValueError("The Kolmogorov-Smirnov test needs at least one value.")
    f = np.asarray(cdf(x), dtype=float)
    d = float(max(
        (np.arange(1, n + 1) / n - f).max(),
        (f - np.arange(0, n) / n).max(),
    ))
    return d, float(kolmogorov(math.sqrt(n) * d))


def dagostino_k2(n, skewness, kurtosis):
    """
    D'Agostino and Pearson's K^2 test of normality from n, the skewness g1 = m3 / m2^1.5 and the
    kurtosis b2 = m4 / m2^2 (central moments with divisor n; b2 is 3 for a normal sample).
    Returns (K^2, p_value), p = exp(-K^2 / 2) (chi-square with 2 degrees of freedom). The same
    transforms as ``scipy.stats.normaltest``: D'Agostino's (1970) for the skewness and Anscombe
    and Glynn's (1983) for the kurtosis (D'Agostino, Belanger and D'Agostino 1990). Arguments
    may be arrays of equal shape; n must be at least 8.
    """
    n = np.asarray(n, dtype=float)
    g1 = np.asarray(skewness, dtype=float)
    b2 = np.asarray(kurtosis, dtype=float)
    if np.any(n < 8):
        raise ValueError("The K^2 test of normality needs at least 8 values.")
    # Skewness (scipy.stats.skewtest).
    y = g1 * np.sqrt((n + 1) * (n + 3) / (6.0 * (n - 2)))
    beta2 = 3.0 * (n * n + 27 * n - 70) * (n + 1) * (n + 3) / (
        (n - 2.0) * (n + 5) * (n + 7) * (n + 9)
    )
    w2 = -1.0 + np.sqrt(2.0 * (beta2 - 1.0))
    delta = 1.0 / np.sqrt(0.5 * np.log(w2))
    a = np.sqrt(2.0 / (w2 - 1.0))
    y = np.where(y == 0, 1.0, y)
    z_skew = delta * np.log(y / a + np.sqrt((y / a) ** 2 + 1.0))
    # Kurtosis (scipy.stats.kurtosistest).
    e = 3.0 * (n - 1) / (n + 1)
    var_b2 = 24.0 * n * (n - 2) * (n - 3) / ((n + 1) * (n + 1.0) * (n + 3) * (n + 5))
    x = (b2 - e) / np.sqrt(var_b2)
    sqrt_beta1 = 6.0 * (n * n - 5 * n + 2) / ((n + 7) * (n + 9)) * np.sqrt(
        6.0 * (n + 3) * (n + 5) / (n * (n - 2) * (n - 3))
    )
    big_a = 6.0 + 8.0 / sqrt_beta1 * \
        (2.0 / sqrt_beta1 + np.sqrt(1.0 + 4.0 / sqrt_beta1 ** 2))
    term1 = 1.0 - 2.0 / (9.0 * big_a)
    denom = 1.0 + x * np.sqrt(2.0 / (big_a - 4.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        term2 = np.sign(denom) * np.where(
            denom == 0.0, np.nan, ((1.0 - 2.0 / big_a) / np.abs(denom)) ** (1.0 / 3.0)
        )
    z_kurt = (term1 - term2) / np.sqrt(2.0 / (9.0 * big_a))
    k2 = z_skew ** 2 + z_kurt ** 2
    p = np.exp(-0.5 * k2)
    if k2.ndim == 0:
        return float(k2), float(p)
    return k2, p


def detectable_loss(units: float, shares: Sequence[float], alpha: float, power: float
                    ) -> Optional[float]:
    r"""
    The smallest share L of one arm's units whose loss the chi-square test on ``units`` counted
    units finds with probability ``power`` at level ``alpha``, whichever arm loses them. None when
    not even the loss of a whole arm would be found that often.

    Without a share L of its units, the arm with planned share q is a part q(1 - L) / (1 - qL) of
    what is left, and Pearson's statistic has noncentrality

    \[
    \lambda = N \sum_j \frac{(p_j - q_j)^2}{q_j} = N q (1 - q) \left(\frac{L}{1 - qL}\right)^2 .
    \]

    With \(\lambda\) the noncentrality that gives the power and
    \(s = \sqrt{\lambda / (N q (1 - q))}\), L = s / (1 + qs), the largest over the arms.
    """
    q = np.asarray(shares, dtype=float) / np.sum(shares)
    df = q.size - 1
    noncentrality = chndtrinc(chi2.ppf(1.0 - alpha, df), df, 1.0 - power)
    s = np.sqrt(noncentrality / (units * q * (1.0 - q)))
    loss = float(np.max(s / (1.0 + q * s)))
    return loss if loss < 1.0 else None
