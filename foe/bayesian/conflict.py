"""
Posterior draws under a MixtureLiftPrior that hold when the prior and the data conflict (roadmap
C1.20, docs/dev/derivations/lift-prior-conflict-draws.md).

The target, in z = (theta_0, l_1, ..., l_m) with theta_0 = log p_0 the control's log rate and
l_i = log p_i - log p_0 challenger i's log lift, is

    pi(z) ∝ prod_k Beta(p_k; a_k, b_k) * prod_k p_k * prod_i g(l_i),

with g the mixture lift prior. For each combination J of g's components (one per challenger)
the posterior restricted to J is log-concave in z; Newton's method finds its mode and the
Gaussian at the mode with the inverse negative Hessian approximates it (Owen 2013, section 9.7).
Their Laplace masses weight the Gaussians into a mixture q_L. The proposal is the defensive
mixture q = delta * p + (1 - delta) * q_L, with p the Beta posteriors (today's draws), so every
weight is at most prod_i g(l_i) / delta (section 9.11, eq. (9.23) and Theorem 9.5), and each
draw's density is the whole mixture (section 9.12, eq. (9.22)).

Combinations are built one challenger at a time: the kept combinations of the first i
challengers are extended by every component of challenger i + 1, refitted, and those with a
Laplace mass of at least MIN_MASS of the total are kept, at most MAX_COMBINATIONS. With one or
two challengers and fitted priors this keeps every combination that matters; what the cap drops
the defensive share still covers, so the estimate stays unbiased.
"""

import math
from dataclasses import dataclass
from typing import List

import numpy as np

from foe.bayesian.priors import MixtureLiftPrior, lift_prior_logpdf

DEFENSIVE_SHARE = 0.1
MIN_MASS = 1e-12
MAX_COMBINATIONS = 256
NEWTON_STEPS = 60
_LOG_2PI = math.log(2.0 * math.pi)


def applicable(a_post: np.ndarray, b_post: np.ndarray) -> bool:
    """
    True when every arm's posterior has b > 1: its log density in theta = log p is then
    strictly concave with its mode inside theta < 0, and Newton's method finds it. (b <= 1
    needs an arm at 100% conversions with a Beta prior of beta <= 1; the caller keeps the
    Beta-posterior draws there.)
    """
    return bool(np.all(np.asarray(b_post) > 1.0) and np.all(np.asarray(a_post) > 0.0))


def _theta(z: np.ndarray) -> np.ndarray:
    """theta_k = log p_k from z: theta_0 = z_0, theta_i = z_0 + z_i."""
    theta = z.copy()
    theta[..., 1:] += z[..., :1]
    return theta


def _beta_parts(theta, a, b):
    """Per arm: a*theta + (b-1)*log(1 - e^theta) (log Beta density in theta, Jacobian included,
    up to its constant), its first and second derivatives."""
    p = np.exp(theta)
    q = -np.expm1(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = a * theta + (b - 1.0) * np.log(q)
        g = a - (b - 1.0) * p / q
        h = -(b - 1.0) * p / (q * q)
    return f, g, h


def _objective(z, a, b, inv_var):
    """Log of the restricted target at z (up to constants), -inf outside theta < 0."""
    theta = _theta(z)
    f, _, _ = _beta_parts(theta, a, b)
    val = f.sum(axis=-1) - 0.5 * (z[..., 1:] ** 2 * inv_var).sum(axis=-1)
    return np.where(np.all(theta < 0, axis=-1), val, -np.inf)


def _grad_hess(z, a, b, inv_var):
    theta = _theta(z)
    _, g, h = _beta_parts(theta, a, b)
    d = z.shape[-1]
    grad = g.copy()
    grad[:, 0] = g.sum(axis=1)
    grad[:, 1:] -= z[:, 1:] * inv_var
    hess = np.zeros((z.shape[0], d, d))
    hess[:, 0, 0] = h.sum(axis=1)
    idx = np.arange(1, d)
    hess[:, 0, idx] = h[:, 1:]
    hess[:, idx, 0] = h[:, 1:]
    hess[:, idx, idx] = h[:, 1:] - inv_var
    return grad, hess


def _newton(z, a, b, inv_var):
    """Damped Newton ascent of the restricted targets, one row per combination."""
    obj = _objective(z, a, b, inv_var)
    for _ in range(NEWTON_STEPS):
        grad, hess = _grad_hess(z, a, b, inv_var)
        step = np.linalg.solve(-hess, grad[:, :, None])[:, :, 0]
        t = np.ones(len(z))
        new = z + step
        new_obj = _objective(new, a, b, inv_var)
        for _ in range(40):
            worse = ~(new_obj >= obj - 1e-12)
            if not worse.any():
                break
            t[worse] *= 0.5
            new[worse] = z[worse] + t[worse, None] * step[worse]
            new_obj[worse] = _objective(new[worse], a, b, inv_var[worse])
        done = np.abs(new - z).max() < 1e-10
        z, obj = new, new_obj
        if done:
            break
    return z, obj


@dataclass(frozen=True)
class LaplaceMixture:
    """The Gaussian mixture q_L in z: weights, means and Cholesky factors of the precisions."""

    log_weights: np.ndarray  # (T,)
    means: np.ndarray  # (T, d)
    prec_chol: np.ndarray  # (T, d, d), precision = L L^T
    cov_chol: np.ndarray  # (T, d, d), covariance = C C^T


def _start(a, b):
    """Each arm's log rate at the mode of its density in theta, and the curvature there."""
    p = a / (a + b - 1.0)
    theta = np.log(p)
    curv = (b - 1.0) * p / (1.0 - p) ** 2
    return theta, curv


def laplace_mixture(a_post: np.ndarray, b_post: np.ndarray, prior: MixtureLiftPrior) -> LaplaceMixture:
    """The Laplace mixture over the prior's component combinations (see the module docstring)."""
    a = np.asarray(a_post, dtype=float)
    b = np.asarray(b_post, dtype=float)
    m = len(a) - 1
    weights = np.asarray(prior.weights, dtype=float)
    active = weights > 0
    log_w = np.log(weights[active])
    inv_s2 = 1.0 / np.asarray(prior.scales, dtype=float)[active] ** 2
    c = len(log_w)
    theta0, curv = _start(a, b)

    combos = np.zeros((1, 0), dtype=int)
    for i in range(1, m + 1):
        combos = np.concatenate(
            [np.repeat(combos, c, axis=0), np.tile(np.arange(c), len(combos))[:, None]], axis=1
        )
        inv_var = inv_s2[combos]  # (T, i)
        sub_a, sub_b = a[: i + 1], b[: i + 1]
        z = np.zeros((len(combos), i + 1))
        z[:, 0] = theta0[0]
        # Start each lift at the precision-weighted mean of the data's lift and the prior's 0.
        data_var = 1.0 / curv[1: i + 1] + 1.0 / curv[0]
        z[:, 1:] = (theta0[1: i + 1] - theta0[0]) / (1.0 + data_var * inv_var)
        z, obj = _newton(z, sub_a, sub_b, inv_var)
        _, hess = _grad_hess(z, sub_a, sub_b, inv_var)
        prec = -hess
        sign, logdet = np.linalg.slogdet(prec)
        mass = (log_w[combos].sum(axis=1) + 0.5 * np.log(inv_var).sum(axis=1) + obj
                - 0.5 * logdet)
        mass = np.where((sign > 0) & np.isfinite(mass), mass, -np.inf)
        rel = mass - mass.max()
        keep = rel >= math.log(MIN_MASS)
        order = np.argsort(-rel)
        keep_idx = order[keep[order]][:MAX_COMBINATIONS]
        combos, z, prec, mass = combos[keep_idx], z[keep_idx], prec[keep_idx], mass[keep_idx]

    log_weights = mass - np.logaddexp.reduce(mass)
    prec_chol = np.linalg.cholesky(prec)
    eye = np.broadcast_to(np.eye(m + 1), prec.shape)
    # covariance = (L L^T)^-1 = L^-T L^-1; C = L^-T is a valid (upper) factor: C C^T = cov.
    cov_chol = np.transpose(np.linalg.solve(prec_chol, eye), (0, 2, 1))
    return LaplaceMixture(log_weights, z, prec_chol, cov_chol)


def _mixture_logpdf(z: np.ndarray, mix: LaplaceMixture) -> np.ndarray:
    d = z.shape[1]
    out = np.full(len(z), -np.inf)
    for lw, mu, chol in zip(mix.log_weights, mix.means, mix.prec_chol):
        y = (z - mu) @ chol
        logpdf = (np.log(np.diag(chol)).sum() - 0.5 * np.einsum("ij,ij->i", y, y)
                  - 0.5 * d * _LOG_2PI)
        out = np.logaddexp(out, lw + logpdf)
    return out


def _beta_logpdf_theta(theta: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normalised log Beta density of p = e^theta plus the Jacobian theta, summed over arms."""
    const = np.array([math.lgamma(x + y) - math.lgamma(x) - math.lgamma(y)
                     for x, y in zip(a, b)])
    f, _, _ = _beta_parts(theta, a, b)
    return np.where(theta < 0, f + const, -np.inf).sum(axis=1)


def draw(
    rng: np.random.Generator,
    a_post: np.ndarray,
    b_post: np.ndarray,
    prior: MixtureLiftPrior,
    mix: LaplaceMixture,
    n: int,
) -> tuple:
    """
    n draws from the defensive proposal: a (num_arms, n) array of rates (a rate of 1 or more has
    weight 0 and is stored as 1) and their unnormalised log importance weights.
    """
    a = np.asarray(a_post, dtype=float)
    b = np.asarray(b_post, dtype=float)
    k = len(a)
    n_def = int(rng.binomial(n, DEFENSIVE_SHARE))
    comp = rng.choice(len(mix.log_weights), size=n - n_def, p=np.exp(mix.log_weights))
    normals = rng.standard_normal((n - n_def, k))
    z_mix = mix.means[comp] + np.einsum("nij,nj->ni", mix.cov_chol[comp], normals)
    p_def = np.stack([rng.beta(a[j], b[j], size=n_def) for j in range(k)], axis=1)
    with np.errstate(divide="ignore"):
        z_def = np.log(p_def)
    z_def[:, 1:] -= z_def[:, :1]
    z = np.concatenate([z_mix, z_def])
    theta = _theta(z)
    base = _beta_logpdf_theta(theta, a, b)  # log p(z), today's proposal density
    log_g = lift_prior_logpdf(prior, z[:, 1:].T).sum(axis=0)
    with np.errstate(invalid="ignore", over="ignore"):
        ratio = _mixture_logpdf(z, mix) - base  # log q_L / p
        log_w = log_g - np.logaddexp(math.log1p(-DEFENSIVE_SHARE) + ratio,
                                     math.log(DEFENSIVE_SHARE))
    log_w = np.where(np.isfinite(base) & np.isfinite(log_w), log_w, -np.inf)
    with np.errstate(over="ignore"):
        samples = np.minimum(np.exp(theta), 1.0).T
    return samples, log_w


def canonical_order(visitors: List[int], conversions: List[int]) -> List[int]:
    """The control first, then the challengers sorted by (visitors, conversions); ties keep the
    caller's order, so arms with identical data swap their results when swapped."""
    challengers = sorted(range(1, len(visitors)),
                         key=lambda i: (int(visitors[i]), int(conversions[i]), i))
    return [0] + challengers
