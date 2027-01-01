"""
Simulated trajectories for the calibration modules of the sequential tests of means and ratio
metrics (roadmap B2, docs/dev/derivations/sequential-means.md, section 7):
test_msprt_means, test_gsd_means and test_sequential_ratio.

Per visitor (section 7.1): each day ``daily`` control visitors and round(daily * ratio)
challenger visitors arrive; 5% of them buy, with spend lognormal (mean 1, shape sigma) or Lomax
(generalized Pareto from 0, mean 1, shape xi), the challenger's scaled by 1 + lift. Ratio metrics
(section 7.3): buyers arrive daily, with 1 + Poisson(0.2) ("single") or Geometric(0.25)
("heavy") orders, log order value 4 + u + e with a buyer effect u ~ N(0, sigma_u) and
e ~ N(0, 0.8); each buyer's orders fall on the day of arrival. Regression adjustment (section 7.4):
each visitor has a value v ~ Gamma(k, 1/k), pre-period purchases Poisson(lam v) and test purchases
Poisson(0.05 v), each purchase lognormal (mean 1, shape sigma); the covariate W is pre-period
revenue, Y test revenue. In the slope-change null the challenger's test purchases are Poisson(0.05),
the same mean without the link to v.

The trajectories are the cumulative sums the engines take, turned into each look's estimates and
variances with the engines' own primitive (``foe.stats.ratio_metric.ratio_estimates``, as
``foe.sequential.means.mean_looks`` does). Each module checks on simulated data that its
statistic equals the engine's.
"""

import functools
import inspect
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from foe.stats.adjusted_mean import adjusted_means
from foe.stats.ratio_metric import ratio_estimates

ALPHA = 0.05
BUY = 0.05  # share of visitors who buy
SIGMA_E = 0.8
CHUNK = 1_000  # replicates simulated at once
WORKERS = int(os.environ.get("FOE_CALIBRATION_WORKERS", min(8, os.cpu_count() or 1)))
STRICT = "FOE_CALIBRATION_SEED" not in os.environ


@dataclass(frozen=True)
class Looks:
    """Each replicate's looks (replicates x days): units, estimates and variances per arm."""

    units: np.ndarray  # challenger units at each look (days,)
    control_units: np.ndarray
    estimate: np.ndarray
    control_estimate: np.ndarray
    variance_var: np.ndarray
    variance_ctrl: np.ndarray

    @property
    def diff(self) -> np.ndarray:
        return self.estimate - self.control_estimate

    @property
    def variance(self) -> np.ndarray:
        return self.variance_var + self.variance_ctrl


def _spend(rng, size, family, shape):
    if family == "lognormal":
        return rng.lognormal(-0.5 * shape * shape, shape, size)
    u = rng.random(size)
    return (1.0 - shape) / shape * (u ** (-shape) - 1.0)


def _visitor_arm(rng, reps, days, per_day, family, shape, scale):
    """Cumulative units, sum and sum of squares per replicate and day for one arm."""
    k = rng.binomial(per_day, BUY, size=(reps, days)).ravel()
    v = scale * _spend(rng, int(k.sum()), family, shape)
    ids = np.repeat(np.arange(k.size), k)
    s1 = np.bincount(ids, weights=v, minlength=k.size).reshape(reps, days).cumsum(1)
    s2 = np.bincount(ids, weights=v * v, minlength=k.size).reshape(reps, days).cumsum(1)
    units = np.arange(1, days + 1) * float(per_day)
    return units, s1, s2


def visitor_looks(rng, reps, days, daily, ratio, family, shapes, lift=0.0) -> Looks:
    """Per-visitor revenue trajectories: control shape shapes[0], challenger shapes[1]."""
    n_c, s_c, q_c = _visitor_arm(rng, reps, days, daily, family, shapes[0], 1.0)
    n_v, s_v, q_v = _visitor_arm(
        rng, reps, days, max(1, round(daily * ratio)), family, shapes[1], 1.0 + lift
    )
    r_c, v_c, _, _ = ratio_estimates(n_c, s_c, n_c, q_c, n_c, s_c)
    r_v, v_v, _, _ = ratio_estimates(n_v, s_v, n_v, q_v, n_v, s_v)
    return Looks(n_v, n_c, r_v, r_c, v_v, v_c)


def _orders(rng, kind, k):
    if kind == "single":
        return 1 + rng.poisson(0.2, k)
    return rng.geometric(0.25, k)


def _ratio_arm(rng, reps, days, per_day, kind, sigma_u, scale):
    k = reps * days * per_day
    n = _orders(rng, kind, k)
    u = rng.normal(0.0, sigma_u, k) if sigma_u > 0 else np.zeros(k)
    owner = np.repeat(np.arange(k), n)
    s = scale * np.bincount(
        owner, weights=np.exp(4.0 + u[owner] + rng.normal(0.0, SIGMA_E, owner.size)), minlength=k
    )
    n = n.astype(float)

    def cum(x):
        return x.reshape(reps, days, per_day).sum(2).cumsum(1)

    units = np.arange(1, days + 1) * float(per_day)
    return units, cum(s), cum(n), cum(s * s), cum(n * n), cum(s * n)


def ratio_looks(rng, reps, days, per_day, ratio, kind, sigma_u, lift=0.0) -> Looks:
    """Revenue-per-order trajectories, buyers as units."""
    c = _ratio_arm(rng, reps, days, per_day, kind, sigma_u, 1.0)
    v = _ratio_arm(rng, reps, days, max(
        1, round(per_day * ratio)), kind, sigma_u, 1.0 + lift)
    r_c, v_c, _, _ = ratio_estimates(*c)
    r_v, v_v, _, _ = ratio_estimates(*v)
    return Looks(v[0], c[0], r_v, r_c, v_v, v_c)


@dataclass(frozen=True)
class AdjustedLooks:
    """Lin's adjusted looks (``adjusted``, the engine's primitive), the variance without the
    population term, and the unadjusted Welch looks of the same draws (``plain``)."""

    adjusted: Looks
    covariance: np.ndarray
    variance_no_term: np.ndarray
    plain: Looks

    @property
    def diff(self) -> np.ndarray:
        return self.adjusted.diff

    @property
    def variance(self) -> np.ndarray:
        return np.maximum(self.adjusted.variance - 2.0 * self.covariance, 0.0)


def _lognormal_sums(rng, counts, sigma):
    """Per entry of ``counts``, the sum of that many lognormal(mean 1, shape sigma) draws."""
    flat = counts.ravel()
    ids = np.repeat(np.arange(flat.size), flat)
    v = rng.lognormal(-0.5 * sigma * sigma, sigma, ids.size)
    return np.bincount(ids, weights=v, minlength=flat.size).reshape(counts.shape)


def _adjusted_arm(rng, reps, days, per_day, k, lam, sigma, linked, scale):
    """Cumulative units and sums (Y, Y², W, W², WY) per replicate and day for one arm."""
    shape = (reps, days, per_day)
    v = rng.gamma(k, 1.0 / k, shape)
    w = _lognormal_sums(rng, rng.poisson(lam * v), sigma)
    y = scale * _lognormal_sums(rng, rng.poisson(BUY * \
                                v if linked else BUY, shape), sigma)

    def cum(x):
        return x.sum(2).cumsum(1)

    units = np.arange(1, days + 1) * float(per_day)
    return units, cum(y), cum(y * y), cum(w), cum(w * w), cum(w * y)


def adjusted_looks(rng, reps, days, daily, ratio, k, lam, sigma, slope_change=False,
                   lift=0.0) -> AdjustedLooks:
    """Per-visitor revenue with a pre-period covariate, scored adjusted and unadjusted."""
    c = _adjusted_arm(rng, reps, days, daily, k, lam, sigma, True, 1.0)
    v = _adjusted_arm(rng, reps, days, max(1, round(daily * ratio)), k, lam, sigma,
                      not slope_change, 1.0 + lift)
    a = adjusted_means(v, c)
    # The population term's share: (b_var - b_ctrl)² P = b_var² P + b_ctrl² P - 2 b_var b_ctrl P,
    # recovered from P = cov / (b_var b_ctrl) would divide by 0, so it is recomputed.
    big_n = v[0] + c[0]
    w = (v[3] + c[3]) / big_n
    spread = np.maximum(v[4] + c[4] - big_n * w * w, 0.0) / big_n ** 2
    no_term = (a.variance_var - a.slope ** 2 * spread) + (
        a.variance_ctrl - a.control_slope ** 2 * spread)
    adjusted = Looks(v[0], c[0], a.estimate, a.control_estimate, a.variance_var,
                     a.variance_ctrl)
    r_c, v_c, _, _ = ratio_estimates(c[0], c[1], c[0], c[2], c[0], c[1])
    r_v, v_v, _, _ = ratio_estimates(v[0], v[1], v[0], v[2], v[0], v[1])
    plain = Looks(v[0], c[0], r_v, r_c, v_v, v_c)
    return AdjustedLooks(adjusted, a.covariance, no_term, plain)


def true_order_value(sigma_u: float) -> float:
    """Expected order value at scale 1: E exp(4 + u + e)."""
    return math.exp(4.0 + sigma_u ** 2 / 2.0 + SIGMA_E ** 2 / 2.0)


def chunks(reps: int):
    """Replicate counts of the chunks a design is simulated in."""
    return [min(CHUNK, reps - i) for i in range(0, reps, CHUNK)]


# ------------------------------------------------------------------------------- design cache


class Designs:
    """
    Cache of a module's designs (all cells of one design share its draws). The module fixture
    computes every design in WORKERS processes when most of the module runs; a narrow selection
    (-k) computes each design when its first cell needs it.
    """

    def __init__(self):
        self.results = {}
        self.functions = {}

    def __call__(self, fn):
        signature = inspect.signature(fn)
        self.functions[fn.__name__] = fn

        @functools.wraps(fn)
        def cached(*args):
            key = (fn.__name__, tuple(signature.bind(*args).arguments.values()))
            if key not in self.results:
                self.results[key] = fn(*args)
            return self.results[key]

        return cached

    def precompute(self, jobs, selected: int, module):
        todo = [j for j in jobs if (j[0], tuple(j[1])) not in self.results]
        if WORKERS > 1 and selected > len(todo):
            with ProcessPoolExecutor(WORKERS) as pool:
                futures = [pool.submit(_run, module, name, args) for name, args in todo]
                for (name, args), future in zip(todo, futures):
                    self.results[(name, tuple(args))] = future.result()


def _run(module, name, args):
    import importlib

    return importlib.import_module(module).DESIGNS.functions[name](*args)
