"""
The Bayesian model for means (roadmap B2; docs/dev/derivations/sequential-means.md, section 6).

Each arm's mean is drawn from its posterior under one of two models, the route:

- "normal": the values are normal with the Normal-Inverse-chi^2 prior (Gelman et al., *Bayesian
  data analysis*, 3rd ed., section 3.3, eqs. (3.6)-(3.7)); under the reference prior
  p(mu, sigma^2) proportional to 1 / sigma^2 the mean is t(n - 1) around ybar with scale
  s / sqrt(n) (section 3.2).
- "lognormal": a hurdle model. The share p of units with a positive value has a Beta posterior
  (per visitor; per transaction p = 1), the logs of the positive values the same
  Normal-Inverse-chi^2 model, and the mean is p exp(mu + sigma^2 / 2). Under the reference prior
  the draws of mu + sigma^2 / 2 are Krishnamoorthy and Mathew's (2003) generalized variable, the
  one ``foe.continuous.lognormal`` tests with.

The route follows C1.11's rule: "lognormal" when every arm has no negative value and its positive
values pass D'Agostino's K^2 test on their logs at the Sidak level ``check_level(arms)``, from
CHECK_MIN_N positive values; "normal" otherwise. A caller who gives a prior also gives the route,
since the prior is on that route's scale.

Each challenger's log lift log(m_i / m_0) gets the lift prior, as importance weights on the
draws, as for conversions. On the route "normal" a draw in which some arm's mean is at or below 0
has no log lift and gets weight 0.

An arm reduces to ArmStats, from its values (``stats_from_values``) or from nine sums
(``stats_from_sums``, SUM_COLUMNS), so a data layer can compute them in SQL; the two give the same
route and, to rounding, the same posterior. Each arm draws from its own stream, seeded from the
call's seed and the arm's statistics, so reordering or renaming arms changes no arm's draws.
"""

import hashlib
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from foe.bayesian.draws import MAX_DRAW_FACTOR, MC_SE_TARGET
from foe.bayesian.priors import (
    AnyLiftPrior,
    BetaPrior,
    MixtureLiftPrior,
    NormalInverseGammaPrior,
    lift_prior_logpdf,
    mc_standard_error,
)
from foe.continuous.lognormal import CHECK_MIN_N, check_level
from foe.core.models import AnalysisUnit, MeanRoute
from foe.stats.goodness_of_fit import dagostino_k2

# Per arm: units, units with a positive value, units with a negative value, the sum and the sum
# of squares of the values, and the first four power sums of the logs of the positive values.
SUM_COLUMNS = (
    "units", "positive_units", "negative_units", "sum", "sum_sq",
    "sum_log", "sum_log_sq", "sum_log_cube", "sum_log_fourth",
)
# The stream of an arm's draws (the conversion engine's streams are 0 to 2).
MEAN_STREAM = 3
# A centred sum of squares at most this fraction of the raw one is 0 (all values equal).
_CONSTANT = 1e-12


@dataclass(frozen=True)
class ArmStats:
    """
    What the model reads of one arm: units n, positive and negative units, the values' mean and
    variance (divisor n - 1), and the logs of the positive values' mean, variance (divisor
    k - 1), skewness g1 and kurtosis b2 (central moments with divisor k). NaN where undefined.
    """

    units: int
    positive: int
    negative: int
    mean: float
    variance: float
    log_mean: float
    log_variance: float
    log_skewness: float
    log_kurtosis: float

    def key(self) -> bytes:
        """The arm's statistics as bytes, the key of its stream."""
        values = np.array([self.units, self.positive, self.negative, self.mean, self.variance,
                           self.log_mean, self.log_variance], dtype="<f8")
        return np.nan_to_num(values, nan=-1.0).tobytes()


def _log_moments(k: int, log_mean: float, c2: float, c3: float, c4: float,
                 raw2: float) -> Tuple[float, float, float, float]:
    """Log mean, variance (divisor k - 1), skewness and kurtosis from central moments."""
    if k == 0:
        log_mean = np.nan
    log_variance = log_skewness = log_kurtosis = np.nan
    if k >= 2:
        if c2 > _CONSTANT * max(raw2, np.finfo(float).tiny):
            log_variance = c2 * k / (k - 1)
            log_skewness = c3 / c2 ** 1.5
            log_kurtosis = c4 / (c2 * c2)
        else:  # all logs equal (or c2 is NaN)
            log_variance = 0.0
    return log_mean, log_variance, log_skewness, log_kurtosis


def stats_from_values(values, unit: AnalysisUnit) -> ArmStats:
    """
    ArmStats of one arm's values, missing values dropped; per transaction zero values are
    dropped too (rows are orders, as in ``ContinuousMetricEngine``).
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if unit == AnalysisUnit.PER_TRANSACTION:
        x = x[x != 0]
    n = int(x.size)
    pos = x[x > 0]
    k = int(pos.size)
    mean = float(x.mean()) if n else np.nan
    variance = float(x.var(ddof=1)) if n >= 2 else np.nan
    if k:
        logs = np.log(pos)
        m = float(logs.mean())
        d = logs - m
        c2, c3, c4 = (float(np.mean(d ** j)) for j in (2, 3, 4))
        raw2 = float(np.mean(logs ** 2))
    else:
        m = c2 = c3 = c4 = raw2 = np.nan
    return ArmStats(n, k, int(np.count_nonzero(x < 0)), mean, variance,
                    *_log_moments(k, m, c2, c3, c4, raw2))


def stats_from_sums(sums, unit: AnalysisUnit) -> ArmStats:
    """
    ArmStats from one arm's sums (a mapping with the keys of SUM_COLUMNS). The values' variance
    comes from sum_sq - n mean^2, and the logs' central moments from their raw power sums, which
    loses digits only when the logs' spread is tiny next to their mean.

    Raises:
        ValueError: If the counts are not whole and non-negative, positive and negative units
            exceed the units, or per transaction there are zero-value units (they are not
            orders: leave them out of the sums).
    """
    counts = []
    for name in ("units", "positive_units", "negative_units"):
        value = float(sums[name])
        if not (value >= 0 and value == int(value)):
            raise ValueError(
                f"{name} must be a whole number at least 0, got {sums[name]!r}.")
        counts.append(int(value))
    n, k, neg = counts
    if k + neg > n:
        raise ValueError("positive_units and negative_units together exceed units.")
    if unit == AnalysisUnit.PER_TRANSACTION and k + neg != n:
        raise ValueError(
            "Per transaction every unit is an order with a non-zero value: units must equal "
            "positive_units + negative_units."
        )
    s, sq = float(sums["sum"]), float(sums["sum_sq"])
    mean = s / n if n else np.nan
    variance = max(sq - n * mean * mean, 0.0) / (n - 1) if n >= 2 else np.nan
    if k:
        r1, r2, r3, r4 = (float(sums[c]) / k for c in SUM_COLUMNS[5:])
        c2 = r2 - r1 * r1
        c3 = r3 - 3.0 * r1 * r2 + 2.0 * r1 ** 3
        c4 = r4 - 4.0 * r1 * r3 + 6.0 * r1 * r1 * r2 - 3.0 * r1 ** 4
        log = _log_moments(k, r1, c2, c3, c4, r2)
    else:
        log = (np.nan,) * 4
    return ArmStats(n, k, neg, mean, variance, *log)


def looks_lognormal(arms: Sequence[ArmStats]) -> bool:
    """
    The rule of ``foe.continuous.paths.looks_lognormal`` on ArmStats: no negative value, at least
    CHECK_MIN_N positive values with logs that are not all equal, and D'Agostino's K^2 on the
    logs not rejecting at ``check_level(len(arms))``, in every arm.
    """
    level = check_level(len(arms))
    for a in arms:
        if a.negative or a.positive < CHECK_MIN_N or not a.log_variance > 0:
            return False
        if dagostino_k2(a.positive, a.log_skewness, a.log_kurtosis)[1] < level:
            return False
    return True


def choose_route(
    arms: Sequence[ArmStats], labels: Sequence[str], route: Optional[MeanRoute],
    prior: Optional[NormalInverseGammaPrior],
) -> MeanRoute:
    """
    The route: ``route`` when given, else the lognormality rule. Checks that every arm has the
    data the route's posterior needs.

    Raises:
        ValueError: If a prior is given without a route; on the route "lognormal" if an arm has
            a negative value or (reference prior) fewer than 2 positive values or logs all
            equal; on the route "normal" if an arm has fewer than 2 units (reference prior) or
            none.
    """
    if prior is not None and route is None:
        raise ValueError(
            "A NormalInverseGammaPrior is on one route's scale (the values, or the logs of the "
            "positive values): pass route='normal' or route='lognormal' with it."
        )
    if route is None:
        route = MeanRoute.LOGNORMAL if looks_lognormal(arms) else MeanRoute.NORMAL
    route = MeanRoute(route)
    need = 1 if prior is not None else 2
    for label, a in zip(labels, arms):
        if route == MeanRoute.LOGNORMAL:
            if a.negative:
                raise ValueError(
                    f"Variant '{label}' has negative values: the route 'lognormal' needs "
                    "values of 0 or more."
                )
            if a.positive < need or (prior is None and not a.log_variance > 0):
                raise ValueError(
                    f"Variant '{label}' needs at least {need} positive values"
                    + (" that are not all equal" if prior is None else "")
                    + " on the route 'lognormal'."
                )
        elif a.units < need:
            raise ValueError(f"Variant '{label}' needs at least {need} units.")
    return route


def posterior(n: int, mean: float, variance: float, prior: Optional[NormalInverseGammaPrior]):
    """
    (mu_n, kappa_n, nu_n, nu_n sigma_n^2) of the Normal-Inverse-chi^2 posterior (Gelman et al.,
    eq. (3.7)); the reference prior is kappa0 = 0, nu0 = -1, nu0 sigma0^2 = 0.
    """
    ss = (n - 1) * variance if n >= 2 and variance > 0 else 0.0
    if prior is None:
        return mean, float(n), float(n - 1), ss
    kappa = prior.kappa0 + n
    mu = (prior.kappa0 * prior.mu0 + n * mean) / kappa
    nu = prior.nu0 + n
    nu_s2 = prior.nu0 * prior.sigma0_sq + ss + \
        prior.kappa0 * n / kappa * (mean - prior.mu0) ** 2
    return mu, kappa, nu, nu_s2


def draw_mean_variance(rng: np.random.Generator, params, size: int):
    """
    Draws (mu, sigma^2) from a Normal-Inverse-chi^2 posterior: sigma^2 = nu_n sigma_n^2 / X with
    X ~ chi^2(nu_n), then mu = mu_n - Z sqrt(sigma^2 / kappa_n). Z is drawn first and X second,
    the order of ``foe.continuous.lognormal``: under the reference prior on the logs,
    mu + sigma^2 / 2 is then its generalized variable from the same stream.
    """
    mu_n, kappa, nu, nu_s2 = params
    z = rng.standard_normal(size)
    sigma2 = nu_s2 / rng.chisquare(nu, size)
    return mu_n - z * np.sqrt(sigma2 / kappa), sigma2


def log_mean_draws(
    rng: np.random.Generator, arm: ArmStats, unit: AnalysisUnit,
    prior: Optional[NormalInverseGammaPrior], beta_prior: BetaPrior, size: int,
) -> np.ndarray:
    """Route "lognormal": draws of the log of the arm's mean, log p + mu + sigma^2 / 2."""
    mu, sigma2 = draw_mean_variance(
        rng, posterior(arm.positive, arm.log_mean, arm.log_variance, prior), size
    )
    out = mu + 0.5 * sigma2
    if unit == AnalysisUnit.PER_VISITOR:
        p = rng.beta(beta_prior.alpha + arm.positive,
                     beta_prior.beta + arm.units - arm.positive, size)
        out += np.log(p)
    return out


def arm_streams(seed: int, arms: Sequence[ArmStats]) -> List[np.random.Generator]:
    """
    One generator per arm: SeedSequence([seed, four 32-bit words of the SHA-256 of the arm's
    statistics, k, MEAN_STREAM]), with k the number of earlier arms with the same statistics.
    """
    seen: dict = {}
    out = []
    for a in arms:
        digest = hashlib.sha256(a.key()).digest()
        words = [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4)]
        k = seen.get(digest, 0)
        seen[digest] = k + 1
        out.append(np.random.default_rng(
            np.random.SeedSequence([int(seed), *words, k, MEAN_STREAM])
        ))
    return out


def _batch(streams, arms, route, unit, prior, beta_prior, size) -> Tuple[np.ndarray, np.ndarray]:
    """(means, log means) of every arm, (arms, size) each; log means NaN where a mean is <= 0."""
    if route == MeanRoute.LOGNORMAL:
        logs = np.stack([log_mean_draws(rng, a, unit, prior, beta_prior, size)
                         for rng, a in zip(streams, arms)])
        return np.exp(logs), logs
    means = np.stack([
        draw_mean_variance(rng, posterior(a.units, a.mean, a.variance, prior), size)[0]
        for rng, a in zip(streams, arms)
    ])
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(means > 0, np.log(np.where(means > 0, means, 1.0)), np.nan)
    return means, logs


def _log_weights(logs: np.ndarray, lift_prior: AnyLiftPrior) -> np.ndarray:
    """Log lift-prior weights of the draws; -inf where some arm's mean is at or below 0."""
    lift = logs[1:] - logs[0]
    ok = np.isfinite(lift).all(axis=0)
    out = np.full(logs.shape[1], -np.inf)
    out[ok] = lift_prior_logpdf(lift_prior, lift[:, ok]).sum(axis=0)
    return out


def _normalise(log_w: np.ndarray) -> np.ndarray:
    top = log_w.max()
    if not np.isfinite(top):
        raise ValueError(
            "No posterior draw has a positive mean in every arm, so the lift prior (on the log "
            "of the ratio of the means) leaves no draw with weight. The means are at or near 0: "
            "wait for more data."
        )
    w = np.exp(log_w - top)
    return w / w.sum()


def weighted_mean_draws(
    arms: Sequence[ArmStats], route: MeanRoute, unit: AnalysisUnit,
    prior: Optional[NormalInverseGammaPrior], beta_prior: BetaPrior,
    lift_prior: AnyLiftPrior, n_samples: int, seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Draws of every arm's mean, (arms, draws), and their normalised lift-prior weights. Under a
    MixtureLiftPrior batches of n_samples more draws (continuing the streams) are added until
    every challenger's P(beat control) has a Monte Carlo standard error of at most MC_SE_TARGET,
    or the draws reach MAX_DRAW_FACTOR * n_samples, as for conversions.
    """
    streams = arm_streams(seed, arms)

    def draw() -> Tuple[np.ndarray, np.ndarray]:
        means, logs = _batch(streams, arms, route, unit, prior, beta_prior, n_samples)
        return means, _log_weights(logs, lift_prior)

    return _until_precise(draw, isinstance(lift_prior, MixtureLiftPrior))


def _worst_beat_se(samples: np.ndarray, weights: np.ndarray) -> float:
    return max(
        mc_standard_error(weights, (samples[i] > samples[0]).astype(float))
        for i in range(1, samples.shape[0])
    )


def _until_precise(draw: Callable, more: bool) -> Tuple[np.ndarray, np.ndarray]:
    samples, log_w = draw()
    weights = _normalise(log_w)
    batches, log_ws = [samples], [log_w]
    while more and len(batches) < MAX_DRAW_FACTOR and _worst_beat_se(samples, weights) > \
            MC_SE_TARGET:
        s, lw = draw()
        batches.append(s)
        log_ws.append(lw)
        samples = np.concatenate(batches, axis=1)
        weights = _normalise(np.concatenate(log_ws))
    return samples, weights


__all__ = [
    "ArmStats",
    "SUM_COLUMNS",
    "choose_route",
    "looks_lognormal",
    "posterior",
    "stats_from_sums",
    "stats_from_values",
    "weighted_mean_draws",
]
