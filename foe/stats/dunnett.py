r"""
Dunnett's single-step critical value for comparing k challengers with a shared control (roadmap
item C2.1; derivation note docs/dev/derivations/multiplicity.md, section 3).

With known variances, the challenger-minus-control statistics \(Z_1, \dots, Z_k\) are jointly
normal with correlation \(\rho_{ij} = \lambda_i \lambda_j\), where

\[
\lambda_i = \sqrt{n_i / (n_i + n_0)}
\]

(Dunnett 1955, eq. (2), as restated by Ivanchenko & Yamnenko 2026, eq. (2); Tamhane & Dunnett 1999,
eq. (4.2)). Writing \(Z_i = \lambda_i U + \sqrt{1 - \lambda_i^2}\, V_i\) with \(U, V_i\) independent
standard normals (Ivanchenko & Yamnenko, eqs. (9)-(10)), the \(Z_i\) are independent given \(U\),
so the two-sided coverage is the one-dimensional integral

\[
P(c) = \int \varphi(u) \prod_i \left[
\Phi\!\left(\frac{c - \lambda_i u}{\sqrt{1 - \lambda_i^2}}\right)
- \Phi\!\left(\frac{-c - \lambda_i u}{\sqrt{1 - \lambda_i^2}}\right)\right] du
\]

and the one-sided coverage has \(\prod_i \Phi((c - \lambda_i u)/\sqrt{1 - \lambda_i^2})\) instead
(Ivanchenko & Yamnenko, eqs. (3)-(6) and (12)-(14), with \(\nu = \infty\)). Dunnett's critical value
\(c\) solves \(P(c) = 1 - \alpha\).

``dunnett_alpha`` turns \(c\) into the per-comparison level \(2\Phi(-c)\) (two-sided) or
\(\Phi(-c)\) (one-sided), so that rejecting at that level is the same as \(|Z_i| \ge c\).
"""

import math
from functools import lru_cache
from typing import Sequence, Tuple

import numpy as np
from scipy import optimize, special

# The standard normal density beyond |u| = 12 is below 1e-31: outside the integral's precision.
_U_MAX = 12.0
# Loadings are rounded before caching; a change in the 12th digit does not move c.
_CACHE_DIGITS = 12


def dunnett_loadings(n_control: float, n_challengers: Sequence[float]) -> np.ndarray:
    r"""
    The loadings \(\lambda_i = \sqrt{n_i / (n_i + n_0)}\) of the product correlation
    \(\rho_{ij} = \lambda_i \lambda_j\) between challenger-minus-control statistics.

    Raises:
        ValueError: a sample size that is not positive and finite.
    """
    n0 = float(n_control)
    ns = np.asarray(n_challengers, dtype=float)
    if not (math.isfinite(n0) and n0 > 0) or ns.size == 0 or not np.all(np.isfinite(ns) & (ns > 0)):
        raise ValueError(
            "Dunnett's correlation needs positive, finite sample sizes in every arm.")
    return np.sqrt(ns / (ns + n0))


_GL_X, _GL_W = np.polynomial.legendre.leggauss(20)
_GL2_X, _GL2_W = np.polynomial.legendre.leggauss(40)
_TOL = 1e-13
_MAX_DEPTH = 30


def _integrand(u: np.ndarray, c: float, lam: np.ndarray, s: np.ndarray, two_sided: bool
               ) -> np.ndarray:
    lu = lam[:, None] * u[None, :]
    inside = special.ndtr((c - lu) / s[:, None])
    if two_sided:
        inside = inside - special.ndtr((-c - lu) / s[:, None])
    return np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi) * np.prod(inside, axis=0)


def _panel(a: float, b: float, f, x: np.ndarray, w: np.ndarray) -> float:
    half, mid = 0.5 * (b - a), 0.5 * (b + a)
    return float(half * np.dot(w, f(mid + half * x)))


def _adaptive(a: float, b: float, f, depth: int = 0) -> float:
    """Gauss-Legendre on [a, b] with 20 and 40 nodes; bisect until they agree."""
    coarse = _panel(a, b, f, _GL_X, _GL_W)
    fine = _panel(a, b, f, _GL2_X, _GL2_W)
    if abs(fine - coarse) <= _TOL or depth >= _MAX_DEPTH:
        return fine
    m = 0.5 * (a + b)
    return _adaptive(a, m, f, depth + 1) + _adaptive(m, b, f, depth + 1)


def _coverage(c: float, lam: np.ndarray, two_sided: bool) -> float:
    s = np.sqrt(1.0 - lam**2)

    def f(u: np.ndarray) -> np.ndarray:
        return _integrand(u, c, lam, s, two_sided)

    # The integrand changes fastest where (±c - λ_i u) crosses 0; with λ_i near 1 these steps are
    # narrow, so the range is split there before the adaptive rule runs.
    cuts = sorted({x / lam_i for lam_i in lam for x in ((c, -c) if two_sided else (c,))
                   if abs(x / lam_i) < _U_MAX})
    edges = [-_U_MAX] + cuts + [_U_MAX]
    return sum(_adaptive(a, b, f) for a, b in zip(edges[:-1], edges[1:]) if b > a)


@lru_cache(maxsize=4096)
def _critical(lam: Tuple[float, ...], alpha: float, two_sided: bool) -> float:
    lam_arr = np.asarray(lam, dtype=float)
    if lam_arr.size == 1:
        return float(special.ndtri(1.0 - (alpha / 2.0 if two_sided else alpha)))
    # c lies between the unadjusted quantile and Bonferroni's.
    lo = float(special.ndtri(1.0 - (alpha / 2.0 if two_sided else alpha)))
    k = lam_arr.size
    hi = float(special.ndtri(1.0 - (alpha / (2.0 * k) if two_sided else alpha / k)))
    target = 1.0 - alpha
    return float(optimize.brentq(lambda c: _coverage(c, lam_arr, two_sided) - target,
                                 lo - 1e-9, hi + 1e-9, xtol=1e-12, rtol=1e-14))


def dunnett_critical(loadings: Sequence[float], alpha: float, two_sided: bool = True) -> float:
    r"""
    Dunnett's single-step critical value: the \(c\) with
    \(P(|Z_i| < c \text{ for all } i) = 1 - \alpha\) (two-sided) or
    \(P(Z_i < c \text{ for all } i) = 1 - \alpha\) (one-sided), for jointly normal statistics with
    correlation \(\lambda_i \lambda_j\).

    Args:
        loadings: \(\lambda_i \in (0, 1)\), one per challenger (``dunnett_loadings``).
        alpha: Familywise level, in (0, 1).
        two_sided: Two-sided (default) or one-sided.

    Raises:
        ValueError: alpha outside (0, 1), no loadings, or a loading outside (0, 1).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1); got {alpha}.")
    lam = np.asarray(loadings, dtype=float)
    if lam.size == 0 or not np.all((lam > 0) & (lam < 1)):
        raise ValueError("Dunnett's loadings must be in (0, 1), at least one.")
    key = tuple(sorted(round(float(x), _CACHE_DIGITS) for x in lam))
    return _critical(key, float(alpha), bool(two_sided))


def dunnett_alpha(
    n_control: float,
    n_challengers: Sequence[float],
    alpha: float,
    two_sided: bool = True,
) -> float:
    r"""
    The per-comparison level of Dunnett's single-step test: \(2\Phi(-c)\) two-sided, \(\Phi(-c)\)
    one-sided, with \(c\) from ``dunnett_critical`` on the loadings of the given sample sizes.
    Rejecting a comparison whose p-value is below this level is rejecting \(|Z_i| \ge c\), and an
    interval at one minus this level is Dunnett's simultaneous interval.

    With one challenger it is ``alpha`` itself.

    Args:
        n_control: Size of the control arm.
        n_challengers: Size of each challenger arm.
        alpha: Familywise level, in (0, 1).
        two_sided: Two-sided (default) or one-sided.
    """
    lam = dunnett_loadings(n_control, n_challengers)
    if lam.size == 1:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1); got {alpha}.")
        return float(alpha)
    c = dunnett_critical(lam, alpha, two_sided)
    tail = float(special.ndtr(-c))
    return 2.0 * tail if two_sided else tail
