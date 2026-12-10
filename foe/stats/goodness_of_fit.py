"""
Goodness-of-fit tests.

ks_one_sample  One-sample Kolmogorov-Smirnov test against a continuous CDF,
               with the asymptotic Kolmogorov p-value (scipy.stats.kstest's
               method="asymp").
"""

import math

import numpy as np
from scipy.special import kolmogorov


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
