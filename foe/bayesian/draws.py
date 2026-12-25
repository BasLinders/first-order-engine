"""
Posterior draws of the Bayesian engine and their lift-prior importance weights.

Each arm draws from its own seeded stream (arm_streams), so an arm's draws do not depend on
where it stands among the arms or on its label. Under a MixtureLiftPrior, weighted_draws draws
from a proposal centred on the posterior (foe.bayesian.conflict; docs/dev/derivations/
lift-prior-conflict-draws.md), on the challengers in a canonical order so that results still do
not depend on the order or the labels, and adds batches of draws until the Monte Carlo error of
every P(beat control) is small enough (docs/dev/derivations/lift-prior-history.md, decision 6).
"""

from typing import List, Optional, Tuple

import numpy as np

from foe.bayesian import conflict
from foe.bayesian.priors import (
    AnyLiftPrior,
    MixtureLiftPrior,
    lift_prior_logpdf,
    mc_standard_error,
)

# Streams of one arm: its posterior draws and its AOV draws (run_monetary_projection).
POSTERIOR_STREAM = 0
AOV_STREAM = 1
# The single stream of the draws under a MixtureLiftPrior (all arms together).
CONFLICT_STREAM = 2

# Under a MixtureLiftPrior the engine adds batches of n_samples draws until every challenger's
# prob_beat_control_mc_se is at most MC_SE_TARGET, up to MAX_DRAW_FACTOR * n_samples draws.
MC_SE_TARGET = 0.005
MAX_DRAW_FACTOR = 10

# Below this Kish effective sample size a result carries RiskFlag.LOW_EFFECTIVE_SAMPLE_SIZE: the
# weighted estimates rest on few draws, and when the lift prior and the data conflict (a narrow
# prior, an effect far outside it) they can be far off while their Monte Carlo standard errors
# look small, even 0.
MIN_EFFECTIVE_SAMPLE_SIZE = 1_000


def arm_streams(
    seed: int, visitors: List[int], conversions: List[int], stream: int
) -> List[np.random.Generator]:
    """
    One generator per arm, seeded from the call's seed and the arm's own data (roadmap C1.4,
    docs/dev/design/property-tests.md section 5): SeedSequence([seed, visitors, conversions, k,
    stream]), with k the number of earlier arms with the same visitors and conversions. An arm
    draws the same values wherever it stands among the arms and whatever its label; arms with
    the same data still draw independently (k), as two posteriors must.
    """
    seen: dict = {}
    out = []
    for n, x in zip(visitors, conversions):
        key = (int(n), int(x))
        k = seen.get(key, 0)
        seen[key] = k + 1
        out.append(np.random.default_rng(
            np.random.SeedSequence([int(seed), key[0], key[1], k, int(stream)])
        ))
    return out


def draw_batch(
    streams: List[np.random.Generator],
    visitors: List[int],
    conversions: List[int],
    priors: Tuple[np.ndarray, np.ndarray],
    n_samples: int,
) -> np.ndarray:
    """A (num_variants, n_samples) array of Beta posterior draws, each arm from its stream."""
    visitors_arr = np.array(visitors, dtype=float)
    conversions_arr = np.array(conversions, dtype=float)
    a_post = priors[0] + conversions_arr
    b_post = priors[1] + (visitors_arr - conversions_arr)
    return np.stack([
        rng.beta(a, b, size=n_samples) for rng, a, b in zip(streams, a_post, b_post)
    ])


def joint_lift_weights(
    samples: np.ndarray,
    lift_prior: Optional[AnyLiftPrior],
) -> np.ndarray:
    """
    Importance weights for the joint (num_variants, n_samples) posterior
    draws under the lift prior (a normal LiftPrior or a MixtureLiftPrior).
    Weights sum to 1.

    The lift prior is applied independently to every challenger's lift
    vs control, so the joint prior is the *product* of the per-challenger
    densities (a sum in log space). One weight vector is shared by every
    downstream quantity (P(best), P(beat control), uplift, monetary
    projection), so they all describe the same posterior.

    lift_prior=None gives uniform weights, the posterior without a lift
    prior; the public methods pass DEFAULT_LIFT_PRIOR instead of None.
    """
    n_samples = samples.shape[1]
    if lift_prior is None or samples.shape[0] < 2:
        return np.full(n_samples, 1.0 / n_samples)
    return _normalise(_log_weights(samples, lift_prior))


def _log_weights(samples: np.ndarray, lift_prior: AnyLiftPrior) -> np.ndarray:
    """Unnormalised log importance weights of the draws (at least two arms)."""
    log_lift = np.log(samples[1:]) - np.log(samples[0])
    return lift_prior_logpdf(lift_prior, log_lift).sum(axis=0)


def _normalise(log_w: np.ndarray) -> np.ndarray:
    w = np.exp(log_w - log_w.max())
    return w / w.sum()


def effective_sample_size(weights: np.ndarray) -> float:
    """
    Kish effective sample size of normalised importance weights. Equals
    n_samples when weights are uniform; falls as the prior and the data
    disagree. A low ESS means the weighted estimates rest on few draws
    and carry more Monte Carlo error than n_samples suggests.
    """
    return float(1.0 / np.sum(weights ** 2))


# Family level of the posterior intervals of the lift, split across k challengers as the fixed
# method's alpha 0.05 is (Sidak): each interval at 0.95 ** (1 / k), equal-tailed
# (docs/dev/derivations/metric-roles-rope.md, section 6.2 and decision 10).
CREDIBLE_FAMILY_LEVEL = 0.95


def credible_level(num_challengers: int) -> float:
    """Level of each challenger's posterior interval: 0.95 ** (1 / k) for k challengers."""
    return CREDIBLE_FAMILY_LEVEL ** (1.0 / num_challengers)


def weighted_quantiles(values: np.ndarray, weights: np.ndarray,
                       probs: Tuple[float, ...]) -> Tuple[float, ...]:
    """
    Quantiles of weighted draws: the weighted empirical distribution function, each draw's mass
    centred on its value and linear between them (with equal weights, the Hazen quantile).
    Draws with weight 0 or a value that is not finite are left out; NaN when none is left.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    keep = (weights > 0) & np.isfinite(values)
    if not keep.any():
        return tuple(float("nan") for _ in probs)
    v, w = values[keep], weights[keep]
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order]
    cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
    return tuple(float(q) for q in np.interp(probs, cdf, v))


def equal_tailed(values: np.ndarray, weights: np.ndarray, level: float
                 ) -> Optional[Tuple[float, float]]:
    """The equal-tailed interval of weighted draws at ``level``; None when it is undefined."""
    tail = (1.0 - level) / 2.0
    low, high = weighted_quantiles(values, weights, (tail, 1.0 - tail))
    if np.isnan(low) or np.isnan(high):
        return None
    return low, high


def _worst_beat_se(samples: np.ndarray, weights: np.ndarray) -> float:
    """The largest Monte Carlo standard error of a challenger's P(beat control)."""
    return max(
        mc_standard_error(weights, (samples[i] > samples[0]).astype(float))
        for i in range(1, samples.shape[0])
    )


def weighted_draws(
    visitors: List[int],
    conversions: List[int],
    priors: Tuple[np.ndarray, np.ndarray],
    lift_prior: AnyLiftPrior,
    n_samples: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Posterior draws and their normalised lift-prior weights. Under a
    MixtureLiftPrior the draws come from the proposal of
    foe.bayesian.conflict (Beta-posterior draws when an arm's posterior has
    b <= 1), and batches of n_samples more draws (continuing the stream)
    are added until every challenger's P(beat control)
    has a Monte Carlo standard error of at most MC_SE_TARGET, or the
    draws reach MAX_DRAW_FACTOR * n_samples: a prior fitted to small
    past effects can leave few draws with weight. The result is the same
    for the same seed and data.
    """
    if isinstance(lift_prior, MixtureLiftPrior) and len(visitors) >= 2:
        a_post = priors[0] + np.asarray(conversions, dtype=float)
        b_post = priors[1] + np.asarray(visitors, dtype=float) - np.asarray(conversions, dtype=float)
        if conflict.applicable(a_post, b_post):
            return _conflict_draws(visitors, conversions, a_post, b_post, lift_prior,
                                   n_samples, seed)
    streams = arm_streams(seed, visitors, conversions, POSTERIOR_STREAM)
    samples = draw_batch(streams, visitors, conversions, priors, n_samples)
    if not isinstance(lift_prior, MixtureLiftPrior) or samples.shape[0] < 2:
        return samples, joint_lift_weights(samples, lift_prior)
    # Each batch's log weights are computed once; only the normalisation changes.
    batches, log_ws = [samples], [_log_weights(samples, lift_prior)]
    weights = _normalise(log_ws[0])
    while (len(batches) < MAX_DRAW_FACTOR
           and _worst_beat_se(samples, weights) > MC_SE_TARGET):
        batches.append(draw_batch(streams, visitors, conversions, priors, n_samples))
        log_ws.append(_log_weights(batches[-1], lift_prior))
        samples = np.concatenate(batches, axis=1)
        weights = _normalise(np.concatenate(log_ws))
    return samples, weights


def _conflict_draws(visitors, conversions, a_post, b_post, lift_prior, n_samples, seed):
    """
    Draws under a MixtureLiftPrior from the defensive Laplace-mixture proposal, run on the
    challengers in canonical order (conflict.canonical_order) with one stream seeded from the
    seed and the arms' data in that order, then put back in the caller's order. Batches are
    added as in weighted_draws; every batch has the same proposal, so their log weights combine.
    """
    order = conflict.canonical_order(visitors, conversions)
    a, b = a_post[order], b_post[order]
    keys = [int(v) for i in order for v in (visitors[i], conversions[i])]
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), *keys, CONFLICT_STREAM]))
    mix = conflict.laplace_mixture(a, b, lift_prior)
    inverse = np.argsort(order)
    samples, log_w = conflict.draw(rng, a, b, lift_prior, mix, n_samples)
    batches, log_ws = [samples[inverse]], [log_w]
    samples, weights = batches[0], _normalise(log_w)
    while (len(batches) < MAX_DRAW_FACTOR
           and _worst_beat_se(samples, weights) > MC_SE_TARGET):
        more, log_w = conflict.draw(rng, a, b, lift_prior, mix, n_samples)
        batches.append(more[inverse])
        log_ws.append(log_w)
        samples = np.concatenate(batches, axis=1)
        weights = _normalise(np.concatenate(log_ws))
    return samples, weights
