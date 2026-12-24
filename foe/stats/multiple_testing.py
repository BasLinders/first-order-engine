r"""
Multiple-testing adjustments, written natively in numpy (roadmap item B3; derivation note
docs/dev/derivations/metric-roles-rope.md, section 3).

Each function returns adjusted p-values: the smallest level at which the procedure rejects the
hypothesis. A hypothesis is rejected at level ``alpha`` when its adjusted value is at most
``alpha``. NaN inputs stay NaN and are not counted among the tests.

- ``holm``: familywise error rate under any dependence (Holm 1979).
- ``benjamini_hochberg``: false discovery rate, for independent or PRDS p-values (Benjamini &
  Hochberg 1995).
- ``benjamini_yekutieli``: false discovery rate under any dependence (Benjamini & Yekutieli
  2001).
- ``e_bh``: false discovery rate from e-values under any dependence (Wang & Ramdas 2022).
"""

import numpy as np


def _valid(values) -> tuple:
    v = np.asarray(values, dtype=float)
    out = np.full(v.shape, np.nan)
    ok = ~np.isnan(v)
    return v, out, ok


def holm(p_values) -> np.ndarray:
    r"""
    Holm's step-down adjusted p-values (Holm 1979; restated by Bartroff & Lai 2011, section 2,
    eqs. (2.1)-(2.2)). With the m valid p-values in increasing order,

    \[
    \tilde p_{(j)} = \max_{i \le j} \min\{1, (m - i + 1)\, p_{(i)}\},
    \]

    the smallest level at which the step-down rule (reject while \(p_{(i)} < \alpha/(m-i+1)\))
    reaches hypothesis j.
    """
    p, out, ok = _valid(p_values)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv, kind="stable")
    scaled = np.minimum(pv[order] * (m - np.arange(m)), 1.0)
    adjusted = np.empty(m)
    adjusted[order] = np.maximum.accumulate(scaled)
    out[ok] = adjusted
    return out


def benjamini_hochberg(p_values) -> np.ndarray:
    r"""
    Benjamini-Hochberg step-up adjusted p-values (q-values; Benjamini & Hochberg 1995, JRSS B
    57, 289-300; restated by Wang & Ramdas 2022, eq. (3)). With the m valid p-values in
    increasing order,

    \[
    \tilde p_{(k)} = \min_{j \ge k} \min\{1, m\, p_{(j)} / j\}.
    \]

    Controls the false discovery rate at \(\alpha m_0/m\) for independent p-values or p-values
    that are PRDS on the true nulls (Wang & Ramdas, Theorem 1).
    """
    p, out, ok = _valid(p_values)
    m = int(ok.sum())
    if m == 0:
        return out

    pv = p[ok]
    order = np.argsort(pv, kind="stable")[::-1]  # largest p first
    ranks = np.arange(m, 0, -1)  # m, m-1, ..., 1
    adjusted = np.minimum.accumulate(pv[order] * m / ranks)
    q = np.empty(m)
    q[order] = np.minimum(adjusted, 1.0)
    out[ok] = q
    return out


def benjamini_yekutieli(p_values) -> np.ndarray:
    r"""
    Benjamini-Yekutieli adjusted p-values: Benjamini-Hochberg at \(\alpha/\ell_m\),
    \(\ell_m = \sum_{i=1}^m 1/i\), which controls the false discovery rate at \(\alpha\) under
    any dependence (Benjamini & Yekutieli 2001; restated by Wang & Ramdas 2022, eq. (4) and
    Theorem 1). Equal to \(\min\{1, \ell_m \tilde p^{BH}\}\).
    """
    p, out, ok = _valid(p_values)
    m = int(ok.sum())
    if m == 0:
        return out
    harmonic = float(np.sum(1.0 / np.arange(1, m + 1)))
    out[ok] = np.minimum(benjamini_hochberg(p[ok]) * harmonic, 1.0)
    return out


def e_bh(e_values) -> np.ndarray:
    r"""
    e-BH adjusted values from e-values (Wang & Ramdas 2022, eq. (1)): the procedure at level
    \(\alpha\) rejects the \(k^*\) largest e-values, \(k^* = \max\{k : k\, e_{[k]}/K \ge
    1/\alpha\}\), which is Benjamini-Hochberg on \(1/e\) (their section 1). The returned value is
    the smallest \(\alpha\) at which a hypothesis is rejected, \(\min_{k \ge r} K/(k\, e_{[k]})\)
    for the hypothesis of rank r, capped at 1.

    Controls the false discovery rate at \(\alpha K_0/K\) for e-values under any dependence
    (Theorem 2). An e-value of 0 gives 1; negative e-values raise.
    """
    e, out, ok = _valid(e_values)
    if np.any(e[ok] < 0):
        raise ValueError("e-values must be non-negative.")
    if not ok.any():
        return out
    with np.errstate(divide="ignore"):
        p = np.where(e[ok] > 0, 1.0 / e[ok], np.inf)
    out[ok] = benjamini_hochberg(np.minimum(p, 1e300))
    return out


__all__ = ["benjamini_hochberg", "benjamini_yekutieli", "e_bh", "holm"]
