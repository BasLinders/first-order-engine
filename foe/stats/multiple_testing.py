"""
Multiple-testing adjustments, written natively in numpy.
"""

import numpy as np


def benjamini_hochberg(p_values) -> np.ndarray:
    """
    Benjamini-Hochberg adjusted p-values (q-values), matching R's
    ``p.adjust(p, method = "BH")``.

    A hypothesis is rejected at false discovery rate ``alpha`` when its
    adjusted value is below ``alpha``. nan inputs stay nan and are not
    counted among the tests, as in R.
    """
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    valid = ~np.isnan(p)
    m = int(valid.sum())
    if m == 0:
        return out

    pv = p[valid]
    order = np.argsort(pv)[::-1]  # largest p first
    ranks = np.arange(m, 0, -1)  # m, m-1, ..., 1
    adjusted = np.minimum.accumulate(pv[order] * m / ranks)
    q = np.empty(m)
    q[order] = np.minimum(adjusted, 1.0)
    out[valid] = q
    return out
