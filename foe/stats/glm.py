"""
Binomial GLM with logit link, fitted by iteratively reweighted least squares.

The fit follows R's glm.fit(family = binomial): the same starting values
(mu = (y n + 0.5) / (n + 1)), the same clamping of the logit link at the
extremes, and the same convergence test on the relative change in deviance,
|dev - dev_old| / (|dev| + 0.1) < 1e-8 and at most 25 iterations, R's
defaults. The covariance is evaluated at the final coefficients (R uses the
weights of the last iteration), from the QR decomposition of the weighted
design, so standard errors are those of the MLE to ~1e-11 instead of ~1e-7.

Aliased columns (linearly dependent on earlier columns, e.g. an interaction
whose variant combination has no data) are detected up front, in column
order, like R's pivoted QR. They are left out of the fit and reported with
nan coefficient and standard error, as R reports NA.

Without an MLE (perfect separation, e.g. a cell with a 0% or 100% rate in a
saturated model), IRLS drifts towards infinite coefficients. The deviance
still settles, so the fit stops at the convergence test or at max_iter and
returns finite but meaningless estimates with huge standard errors, as R
does. `boundary` then reports fitted probabilities numerically 0 or 1 (R's
"fitted probabilities numerically 0 or 1 occurred"). Callers that know their
model's structure should also check for separation directly.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import xlogy

_EPS = np.finfo(float).eps
# R's binomial()$linkinv and $mu.eta (family.c) clamp the logit link beyond
# |eta| > 30: exp(eta) becomes eps or 1/eps, and dmu/deta becomes eps.
_THRESH = 30.0
# R's glm.fit: fitted probabilities within 10 eps of 0 or 1 are on the boundary.
_BOUNDARY = 10 * _EPS
# Relative residual norm below which a column counts as aliased (R's qr tol).
_ALIAS_TOL = 1e-7


@dataclass(frozen=True)
class BinomialGLMResult:
    params: np.ndarray
    bse: np.ndarray
    cov: np.ndarray
    aliased: np.ndarray
    fitted: np.ndarray
    deviance: float
    iterations: int
    converged: bool
    boundary: bool


def _linkinv(eta: np.ndarray) -> np.ndarray:
    tmp = np.exp(np.clip(eta, -_THRESH, _THRESH))
    tmp = np.where(eta < -_THRESH, _EPS, np.where(eta > _THRESH, 1.0 / _EPS, tmp))
    return tmp / (1.0 + tmp)


def _mu_eta(eta: np.ndarray) -> np.ndarray:
    out = np.full_like(eta, _EPS)
    inner = np.abs(eta) <= _THRESH
    e = np.exp(eta[inner])
    out[inner] = e / (1.0 + e) ** 2
    return out


def _deviance(y: np.ndarray, mu: np.ndarray, n: np.ndarray) -> float:
    terms = xlogy(y, y / mu) + xlogy(1.0 - y, (1.0 - y) / (1.0 - mu))
    return float(2.0 * np.sum(n * terms))


def _aliased_columns(X: np.ndarray) -> np.ndarray:
    """Columns that are linear combinations of earlier columns."""
    aliased = np.zeros(X.shape[1], dtype=bool)
    basis = np.zeros((X.shape[0], 0))
    for j in range(X.shape[1]):
        col = X[:, j]
        norm = np.linalg.norm(col)
        resid = col - basis @ (basis.T @ col)
        if norm == 0.0 or np.linalg.norm(resid) <= _ALIAS_TOL * norm:
            aliased[j] = True
            continue
        basis = np.column_stack([basis, resid / np.linalg.norm(resid)])
    return aliased


def binomial_glm(
    X, successes, trials, *, tol: float = 1e-8, max_iter: int = 25
) -> BinomialGLMResult:
    """
    Fits logit(p) = X b to binomial counts by maximum likelihood.
    X must already contain the intercept column; one row per observation
    (aggregated cell), with `successes` out of `trials`.
    """
    X = np.asarray(X, dtype=float)
    k = np.asarray(successes, dtype=float)
    n = np.asarray(trials, dtype=float)
    if X.ndim != 2 or k.ndim != 1 or k.shape != n.shape or X.shape[0] != k.shape[0]:
        raise ValueError(
            "X must be 2-D with one row per element of successes and trials.")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(k)) and np.all(np.isfinite(n))):
        raise ValueError("X, successes and trials must be finite.")
    if np.any(n <= 0) or np.any(k < 0) or np.any(k > n):
        raise ValueError("Need trials > 0 and 0 <= successes <= trials.")

    aliased = _aliased_columns(X)
    Xk = X[:, ~aliased]
    y = k / n

    mu = (n * y + 0.5) / (n + 1.0)
    eta = np.log(mu / (1.0 - mu))
    dev = _deviance(y, mu, n)
    beta = np.zeros(Xk.shape[1])
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        d = _mu_eta(eta)
        z = eta + (y - mu) / d
        sw = np.sqrt(n * d * d / (mu * (1.0 - mu)))
        beta = np.linalg.lstsq(Xk * sw[:, None], z * sw, rcond=None)[0]
        eta = Xk @ beta
        mu = _linkinv(eta)
        dev_old, dev = dev, _deviance(y, mu, n)
        if abs(dev - dev_old) / (abs(dev) + 0.1) < tol:
            converged = True
            break

    d = _mu_eta(eta)
    sw = np.sqrt(n * d * d / (mu * (1.0 - mu)))
    r_inv = np.linalg.inv(np.linalg.qr(Xk * sw[:, None], mode="r"))
    cov_k = r_inv @ r_inv.T

    p = X.shape[1]
    params = np.full(p, np.nan)
    params[~aliased] = beta
    cov = np.full((p, p), np.nan)
    keep = np.flatnonzero(~aliased)
    cov[np.ix_(keep, keep)] = cov_k
    bse = np.sqrt(np.diag(cov))
    boundary = bool(np.any(mu < _BOUNDARY) or np.any(mu > 1.0 - _BOUNDARY))
    return BinomialGLMResult(params, bse, cov, aliased, mu, dev, iterations, converged, boundary)
