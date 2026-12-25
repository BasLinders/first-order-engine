"""
Posterior draws under a MixtureLiftPrior when the prior and the data conflict (roadmap C1.20,
docs/dev/derivations/lift-prior-conflict-draws.md): the probabilities against exact quadrature,
the weight bound, order invariance, seeds, and the cases that keep the Beta-posterior draws.
"""

import math

import numpy as np
import pytest
from scipy.special import betaln

from foe.bayesian import BayesianEngine, BetaPrior, LiftPrior, MixtureLiftPrior
from foe.bayesian import conflict
from foe.bayesian.draws import (
    POSTERIOR_STREAM,
    arm_streams,
    draw_batch,
    effective_sample_size,
    joint_lift_weights,
    weighted_draws,
)
from foe.bayesian.priors import lift_prior_logpdf, mc_standard_error
from foe.core.models import ExperimentInput

# A prior like one fitted to past experiments with true lifts of about +-2%: nearly all weight
# on the smallest scales, a little on wider ones.
NARROW = MixtureLiftPrior(scales=(0.001, 0.005, 0.02, 0.08, 0.3),
                          weights=(0.6, 0.3, 0.0999, 1e-4, 1e-8))
# A prior fitted to 30 past experiments in a world of lifts of about +-2% (calibration module
# test_lift_prior_conflict): all but 4e-10 of the weight on the smallest scale.
FITTED = MixtureLiftPrior(
    scales=(0.001, 0.0014, 0.002, 0.0028, 0.004, 0.0057, 0.008, 0.0113),
    weights=(1 - 3.87e-10, 2.43e-10, 8.03e-11, 3.43e-11, 1.60e-11, 7.75e-12, 3.82e-12, 1.90e-12))
ONES = (np.ones(2), np.ones(2))


def exact_beat(n, x0, x1, prior):
    """P(log lift > 0) under Beta(1, 1) priors and the mixture, by quadrature: theta0 on a grid
    over both arms' log rates, the lift per component around the product of the component and
    the likelihood."""
    a = np.array([1.0 + x0, 1.0 + x1])
    b = np.array([1.0 + n - x0, 1.0 + n - x1])
    m = np.log(a / (a + b))
    s = np.sqrt(1.0 / a - 1.0 / (a + b))
    theta = np.linspace((m - 20 * s).min(), min((m + 20 * s).max(), -1e-9), 1201)

    def log_beta(t, ak, bk):
        return ak * t + (bk - 1) * np.log(-np.expm1(t)) - betaln(ak, bk)

    # In log space throughout: under strong conflict the mass lies far out in both arms'
    # densities, where their products underflow.
    l0 = log_beta(theta, a[0], b[0])
    log_tot = np.full(theta.size, -np.inf)
    log_pos = np.full(theta.size, -np.inf)
    for j, t in enumerate(theta):
        c = m[1] - t
        for sc, w in zip(prior.scales, prior.weights):
            if w <= 0:
                continue
            # Around the product of the component and the likelihood: under strong conflict
            # it lies far out in both, and their overlap of +-14 spreads can be empty.
            mid = c * sc ** 2 / (sc ** 2 + s[1] ** 2)
            spread = sc * s[1] / math.sqrt(sc ** 2 + s[1] ** 2)
            lo, hi = mid - 20 * spread, mid + 20 * spread
            for x_lo, x_hi, is_pos in ((lo, min(hi, 0.0), False), (max(lo, 0.0), hi, True)):
                if x_lo >= x_hi:
                    continue
                ell = np.linspace(x_lo, x_hi, 801)
                lf = (log_beta(t + ell, a[1], b[1]) - 0.5 * (ell / sc) ** 2
                      + math.log(w / sc) + l0[j])
                top = lf.max()
                if not np.isfinite(top):
                    continue
                v = top + math.log(np.trapezoid(np.exp(lf - top), ell))
                log_tot[j] = np.logaddexp(log_tot[j], v)
                if is_pos:
                    log_pos[j] = np.logaddexp(log_pos[j], v)
    top = log_tot.max()
    return float(np.trapezoid(np.exp(log_pos - top), theta)
                 / np.trapezoid(np.exp(log_tot - top), theta))


@pytest.mark.parametrize("n, x0, x1, prior", [
    (5_000, 150, 155, NARROW),        # agreement
    (5_000, 150, 224, NARROW),        # a 40% lift against a prior of about +-2%
    (50_000, 1_500, 1_926, NARROW),   # a 25% log lift at 50,000 visitors an arm
    # A 63% log lift: the posterior keeps about 80% of its mass on the 0.001 scale, with the
    # control's rate 14 standard deviations into its own tail.
    (50_000, 1_495, 2_800, FITTED),
])
def test_probability_matches_quadrature(n, x0, x1, prior):
    s, w = weighted_draws([n, n], [x0, x1], ONES, prior, 100_000, 3)
    beat = (s[1] > s[0]).astype(float)
    se = mc_standard_error(w, beat)
    assert abs(w @ beat - exact_beat(n, x0, x1, prior)) <= 4 * max(se, 1e-4)
    assert effective_sample_size(w) > 80_000


def test_weights_are_bounded_by_the_defensive_share():
    a = np.array([151.0, 225.0])
    b = np.array([4851.0, 4777.0])
    mix = conflict.laplace_mixture(a, b, NARROW)
    samples, log_w = conflict.draw(np.random.default_rng(0), a, b, NARROW, mix, 50_000)
    lifts = np.log(samples[1:]) - np.log(samples[0])
    log_g = lift_prior_logpdf(NARROW, lifts).sum(axis=0)
    finite = np.isfinite(log_w)
    assert finite.mean() > 0.99
    assert np.all(log_w[finite] <= log_g[finite] - \
                  math.log(conflict.DEFENSIVE_SHARE) + 1e-9)


def test_laplace_components_sit_at_the_restricted_modes():
    a = np.array([151.0, 225.0, 160.0])
    b = np.array([4851.0, 4777.0, 4842.0])
    mix = conflict.laplace_mixture(a, b, NARROW)
    assert np.isclose(np.exp(mix.log_weights).sum(), 1.0)
    assert len(mix.log_weights) <= conflict.MAX_COMBINATIONS
    # Precision and covariance factors are inverse to each other.
    for prec, cov in zip(mix.prec_chol, mix.cov_chol):
        assert np.allclose((prec @ prec.T) @ (cov @ cov.T), np.eye(3), atol=1e-8)


def test_results_do_not_depend_on_order_or_labels():
    data = ExperimentInput(visitors=[5000, 5000, 6000], conversions=[150, 210, 190],
                           labels=["ctl", "a", "b"])
    swapped = ExperimentInput(visitors=[5000, 6000, 5000], conversions=[150, 190, 210],
                              labels=["ctl", "x", "y"])
    e = BayesianEngine()
    r1 = {r.variant_label: r for r in e.run_probability_analysis(
        data, lift_prior=NARROW, n_samples=20_000, seed=8)}
    r2 = {r.variant_label: r for r in e.run_probability_analysis(
        swapped, lift_prior=NARROW, n_samples=20_000, seed=8)}
    for mine, theirs in (("a", "y"), ("b", "x")):
        assert r1[mine].prob_beat_control == r2[theirs].prob_beat_control
        assert r1[mine].prob_being_best == r2[theirs].prob_being_best


def test_same_seed_same_draws_other_seed_other_draws():
    a = weighted_draws([5000, 5000], [150, 180], ONES, NARROW, 10_000, 5)
    b = weighted_draws([5000, 5000], [150, 180], ONES, NARROW, 10_000, 5)
    c = weighted_draws([5000, 5000], [150, 180], ONES, NARROW, 10_000, 6)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])


def _beta_posterior_draws(visitors, conversions, priors, lift_prior, n, seed):
    streams = arm_streams(seed, visitors, conversions, POSTERIOR_STREAM)
    samples = draw_batch(streams, visitors, conversions, priors, n)
    return samples, joint_lift_weights(samples, lift_prior)


def test_a_normal_lift_prior_keeps_the_beta_posterior_draws():
    prior = LiftPrior(0.0, 0.1)
    s, w = weighted_draws([5000, 5000], [150, 224], ONES, prior, 20_000, 2)
    s0, w0 = _beta_posterior_draws([5000, 5000], [150, 224], ONES, prior, 20_000, 2)
    assert np.array_equal(s, s0) and np.array_equal(w, w0)


def test_posterior_with_b_at_most_one_keeps_the_beta_posterior_draws():
    # A Beta prior with beta = 0.5 and an arm at 100% conversions: b = 0.5 there.
    priors = (np.full(2, 1.0), np.full(2, 0.5))
    assert not conflict.applicable(priors[0] + [20, 20], priors[1] + [5, 0])
    s, w = weighted_draws([25, 20], [20, 20], priors, NARROW, 20_000, 2)
    s0, w0 = _beta_posterior_draws([25, 20], [20, 20], priors, NARROW, 20_000, 2)
    assert np.array_equal(s[:, :20_000], s0)


def test_five_arms_run_with_a_fitted_like_prior():
    visitors = [20_000] * 5
    conversions = [600, 640, 610, 700, 590]
    s, w = weighted_draws(visitors, conversions,
                          (np.ones(5), np.ones(5)), NARROW, 20_000, 1)
    assert s.shape[0] == 5
    assert effective_sample_size(w) > 0.5 * s.shape[1]


def test_engine_flag_is_absent_under_conflict():
    data = ExperimentInput(visitors=[50_000, 50_000], conversions=[1500, 1926])
    r = BayesianEngine().run_probability_analysis(data, lift_prior=NARROW, seed=1)[0]
    assert not r.risk_flags
    assert r.n_samples == 100_000


def test_beta_prior_with_history_still_uses_the_proposal():
    data = ExperimentInput(visitors=[5000, 5000], conversions=[150, 224])
    r = BayesianEngine().run_probability_analysis(
        data, beta_prior=BetaPrior(2.0, 60.0), lift_prior=NARROW, n_samples=20_000, seed=3)[0]
    assert 0.0 < r.prob_beat_control < 1.0
    assert r.prob_beat_control_mc_se < 0.01
