"""
Skewness-corrected score statistics for binomial rates (roadmap item C1.9).

Laud (2017), *Equal-tailed confidence intervals for comparison of rates*, Pharmaceutical
Statistics 16(5):334-348, following Gart & Nam (1990). With a contrast S, its variance V and
third central moment mu3 at the null value, the corrected score Z solves eq. (3),

    Z = S / sqrt(V) - (Z**2 - 1) * mu3 / (6 * V**1.5),

which Appendix A.5 writes as the quadratic A Z**2 + B Z + C = 0 with A = mu3 / (6 V),
B = sqrt(V), C = -(S + A). The root used, Z = -2C / (B + sqrt(B**2 - 4AC)), equals Laud's
(-B + sqrt(B**2 - 4AC)) / (2A) and stays exact as A -> 0, where Z = S / sqrt(V).

Derivation and evidence: docs/dev/derivations/two-proportion-skewness.md.
"""

import numpy as np


def corrected_score(s, v, mu3) -> np.ndarray:
    """
    The skewness-corrected score Z of Laud (2017), eq. (3), elementwise.

    Edge cases: V <= 0 (no variance) gives 0. When the quadratic has no real root
    (B**2 - 4AC < 0, a large score against the direction of the skew), Z is the vertex
    -B / (2A), where the two sides of eq. (3) come closest.
    """
    s, v, mu3 = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (s, v, mu3)))
    ok = v > 0
    v_safe = np.where(ok, v, 1.0)
    a = np.where(ok, mu3, 0.0) / (6.0 * v_safe)
    b = np.sqrt(v_safe)
    c = -(np.where(ok, s, 0.0) + a)
    disc = b * b - 4.0 * a * c
    real = disc >= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        root = -2.0 * c / (b + np.sqrt(np.where(real, disc, 0.0)))
        vertex = -b / (2.0 * a)
    z = np.where(real, root, vertex)
    return np.where(ok & np.isfinite(z), z, 0.0)


def two_sample_score_z(x1, n1, x2, n2) -> np.ndarray:
    """
    Corrected score Z for H0: p1 = p2 (rate 1 minus rate 2), elementwise.

    Laud (2017), Appendix A.1 (rate difference) at theta = 0, where the restricted estimates
    are the pooled rate p = (x1 + x2) / N, N = n1 + n2:

        S = x1/n1 - x2/n2,  V = p(1 - p)(1/n1 + 1/n2) N/(N - 1),
        mu3 = p(1 - p)(1 - 2p)(1/n1**2 - 1/n2**2).

    mu3 is 0 for equal arms, so Z is then the pooled z times sqrt((N - 1)/N). An empty arm
    (n1 or n2 = 0) gives 0.
    """
    x1, n1, x2, n2 = (np.asarray(a, dtype=float) for a in (x1, n1, x2, n2))
    ok = (n1 > 0) & (n2 > 0)
    n1s, n2s = np.where(ok, n1, 1.0), np.where(ok, n2, 1.0)
    big_n = n1s + n2s
    p = (x1 + x2) / big_n
    s = x1 / n1s - x2 / n2s
    v = p * (1.0 - p) * (1.0 / n1s + 1.0 / n2s) * big_n / (big_n - 1.0)
    mu3 = p * (1.0 - p) * (1.0 - 2.0 * p) * (1.0 / n1s**2 - 1.0 / n2s**2)
    return np.where(ok, corrected_score(s, np.where(ok, v, 0.0), mu3), 0.0)


def one_sample_score_z(x, n, p0: float) -> np.ndarray:
    """
    Corrected score Z for H0: p = p0, elementwise.

    Laud (2017), Appendix A.4 (single binomial rate): S = x/n - p0, V = p0(1 - p0)/n,
    mu3 = p0(1 - p0)(1 - 2p0)/n**2. n = 0, or p0 at 0 or 1, gives 0.
    """
    x, n = np.asarray(x, dtype=float), np.asarray(n, dtype=float)
    ok = n > 0
    ns = np.where(ok, n, 1.0)
    q = p0 * (1.0 - p0)
    v = np.where(ok, q / ns, 0.0)
    mu3 = q * (1.0 - 2.0 * p0) / ns**2
    return corrected_score(x / ns - p0, v, mu3)


__all__ = ["corrected_score", "one_sample_score_z", "two_sample_score_z"]
