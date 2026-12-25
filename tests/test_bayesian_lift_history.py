"""
Lift prior estimated from past experiments (roadmap C1.16,
docs/dev/derivations/lift-prior-history.md): the EM fit, its validation, the
mixture prior in the engine (weights, draw top-up, settings echo) and the
facade and JSON paths.
"""

import json
import math

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import norm

from foe.analysis.facade import analyze
from foe.bayesian import (
    MIN_PAST_EXPERIMENTS,
    MIXTURE_SCALES,
    BayesianEngine,
    LiftPrior,
    MixtureLiftPrior,
    estimate_lift_prior,
    prior_prob_positive_lift,
)
from foe.bayesian.draws import MAX_DRAW_FACTOR, MC_SE_TARGET, joint_lift_weights
from foe.bayesian.priors import lift_prior_logpdf
from foe.core.models import BusinessCaseInput, ExperimentInput
from foe.schemas import from_json, to_json


def past(k=40, tau=0.03, visitors=20_000, rate=0.05, seed=1):
    """k past experiments whose true log lifts are N(0, tau**2)."""
    rng = np.random.default_rng(seed)
    lift = tau * rng.standard_normal(k)
    n = np.full(k, visitors)
    x0 = rng.binomial(n, rate)
    x1 = rng.binomial(n, np.minimum(rate * np.exp(lift), 1.0))
    return np.column_stack([x0, n, x1, n])


def marginal_loglik(rows, weights):
    x0, n0, x1, n1 = np.asarray(rows, dtype=float).T
    y = np.log(x1 / n1) - np.log(x0 / n0)
    v = 1 / x1 - 1 / n1 + 1 / x0 - 1 / n0
    s = np.asarray(MIXTURE_SCALES)
    dens = norm.pdf(y[:, None], 0.0, np.sqrt(s[None, :] ** 2 + v[:, None]))
    return float(np.sum(np.log(dens @ np.asarray(weights))))


# --- The fit ---

def test_grid_is_the_decided_one():
    assert len(MIXTURE_SCALES) == 22
    assert MIXTURE_SCALES[0] == pytest.approx(0.001)
    assert MIXTURE_SCALES[-1] == pytest.approx(0.001 * 2 ** 10.5)
    assert MIN_PAST_EXPERIMENTS == 10


def test_fit_reports_its_size_and_likelihood():
    rows = past()
    prior = estimate_lift_prior(rows)
    assert prior.n_experiments == 40
    assert prior.scales == MIXTURE_SCALES
    assert sum(prior.weights) == pytest.approx(1.0)
    assert prior.log_likelihood == pytest.approx(
        marginal_loglik(rows, prior.weights), abs=1e-9)


def _lik(rows):
    x0, n0, x1, n1 = np.asarray(rows, dtype=float).T
    y = np.log(x1 / n1) - np.log(x0 / n0)
    v = 1 / x1 - 1 / n1 + 1 / x0 - 1 / n0
    s = np.asarray(MIXTURE_SCALES)
    return norm.pdf(y[:, None], 0.0, np.sqrt(s[None, :] ** 2 + v[:, None]))


@pytest.mark.parametrize("k, tau, seed", [(10, 0.02, 1), (30, 0.05, 7), (100, 0.02, 3),
                                          (300, 0.10, 4), (1000, 0.03, 5)])
def test_fit_is_the_maximum(k, tau, seed):
    # The log likelihood is concave in the weights, so L(w*) - L(w) <= K (max_k g_k - 1),
    # with g_k the mean over rows of lik_ik / (lik_i . w): a certificate of the maximum.
    rows = past(k=k, tau=tau, seed=seed)
    prior = estimate_lift_prior(rows)
    lik = _lik(rows)
    w = np.asarray(prior.weights)
    g = (lik / (lik @ w)[:, None]).mean(axis=0)
    assert k * (g.max() - 1.0) <= 1e-6
    assert np.allclose(g[w > 1e-6], 1.0, atol=1e-6)


def test_fit_beats_em_and_a_general_optimiser():
    rows = past(k=100, tau=0.02, seed=3)
    prior = estimate_lift_prior(rows)
    lik = _lik(rows)
    w = np.full(len(MIXTURE_SCALES), 1.0 / len(MIXTURE_SCALES))
    for _ in range(5_000):  # EM (Stephens 2017, eq. (2.5)), which approaches the maximum slowly
        w = w * (lik / (lik @ w)[:, None]).mean(axis=0)
    assert prior.log_likelihood >= marginal_loglik(rows, w) - 1e-9

    def neg(theta):
        v = np.exp(theta - theta.max())
        return -marginal_loglik(rows, v / v.sum())

    best = minimize(neg, np.zeros(len(MIXTURE_SCALES)), method="Powell")
    assert prior.log_likelihood >= -best.fun - 1e-9


def test_fit_tracks_the_spread_of_the_true_lifts():
    narrow = estimate_lift_prior(past(k=200, tau=0.01, visitors=200_000, seed=2))
    wide = estimate_lift_prior(past(k=200, tau=0.10, visitors=200_000, seed=2))
    assert narrow.std_log_lift < 0.02
    assert 0.07 < wide.std_log_lift < 0.13


def test_mixture_is_centred_at_zero():
    prior = estimate_lift_prior(past())
    assert prior.mean_log_lift == 0.0
    assert prior_prob_positive_lift(prior) == 0.5


def test_fit_is_unchanged_by_row_order():
    rows = past(seed=5)
    a = estimate_lift_prior(rows)
    b = estimate_lift_prior(rows[::-1])
    assert np.allclose(a.weights, b.weights, atol=1e-8)


@pytest.mark.parametrize("rows, match", [
    (past(k=9), "at least 10"),
    (np.vstack([past(k=10), [[0, 1000, 5, 1000]]]), "at least one conversion"),
    (np.vstack([past(k=10), [[5, 1000, 0, 1000]]]), "at least one conversion"),
    (np.vstack([past(k=10), [[50, 40, 5, 1000]]]), "no more"),
    (np.vstack([past(k=10), [[5.5, 1000, 5, 1000]]]), "whole"),
    (np.vstack([past(k=10), [[np.nan, 1000, 5, 1000]]]), "whole"),
    (past(k=12)[:, :3], "rows of"),
])
def test_fit_refuses_bad_input(rows, match):
    with pytest.raises(ValueError, match=match):
        estimate_lift_prior(rows)


@pytest.mark.parametrize("kwargs", [
    {"scales": (), "weights": ()},
    {"scales": (0.01, 0.02), "weights": (1.0,)},
    {"scales": (0.0,), "weights": (1.0,)},
    {"scales": (0.01, 0.02), "weights": (0.7, 0.7)},
    {"scales": (0.01, 0.02), "weights": (1.5, -0.5)},
])
def test_mixture_validates_itself(kwargs):
    with pytest.raises(ValueError):
        MixtureLiftPrior(**kwargs)


def test_mixture_density_is_the_weighted_sum():
    prior = MixtureLiftPrior(scales=(0.01, 0.05), weights=(0.3, 0.7))
    x = np.array([-0.1, 0.0, 0.02, 0.3])
    want = np.log(0.3 * norm.pdf(x, 0, 0.01) + 0.7 * norm.pdf(x, 0, 0.05))
    assert np.allclose(lift_prior_logpdf(prior, x), want)
    assert prior.std_log_lift == pytest.approx(
        np.sqrt(0.3 * 0.01 ** 2 + 0.7 * 0.05 ** 2))


# --- In the engine ---

DATA = ExperimentInput(visitors=[5000, 5000], conversions=[250, 280])


def test_one_scale_mixture_weights_like_the_normal_prior():
    samples = np.random.default_rng(0).beta(
        [[250], [280]], [[4750], [4720]], size=(2, 5000))
    a = joint_lift_weights(samples, MixtureLiftPrior(scales=(0.05,), weights=(1.0,)))
    b = joint_lift_weights(samples, LiftPrior(0.0, 0.05))
    assert np.allclose(a, b)


def test_one_scale_mixture_agrees_with_the_normal_prior_in_the_engine():
    e = BayesianEngine()
    mix = e.run_probability_analysis(DATA, lift_prior=MixtureLiftPrior((0.2,), (1.0,)),
                                     n_samples=20_000, seed=4)[0]
    normal = e.run_probability_analysis(DATA, lift_prior=LiftPrior(0.0, 0.2),
                                        n_samples=20_000, seed=4)[0]
    # The mixture draws from its own proposal (C1.20): the same posterior, other draws.
    assert normal.n_samples == 20_000
    se = math.hypot(mix.prob_beat_control_mc_se, normal.prob_beat_control_mc_se)
    assert abs(mix.prob_beat_control - normal.prob_beat_control) <= 4 * se


def test_narrow_mixture_adds_draws_until_the_error_is_small():
    prior = MixtureLiftPrior(scales=(0.01, 0.02), weights=(0.5, 0.5))
    r = BayesianEngine().run_probability_analysis(DATA, lift_prior=prior,
                                                  n_samples=10_000, seed=4)[0]
    assert r.n_samples % 10_000 == 0
    assert 10_000 < r.n_samples <= MAX_DRAW_FACTOR * 10_000
    assert r.prob_beat_control_mc_se <= MC_SE_TARGET or r.n_samples == MAX_DRAW_FACTOR * 10_000


def test_draws_stop_at_the_cap():
    # 5,000 draws cannot bring the standard error of a probability near 0.5 to 0.005.
    prior = MixtureLiftPrior(scales=(0.001,), weights=(1.0,))
    r = BayesianEngine().run_probability_analysis(DATA, lift_prior=prior,
                                                  n_samples=500, seed=4)[0]
    assert r.n_samples == MAX_DRAW_FACTOR * 500


def test_top_up_is_seeded():
    prior = MixtureLiftPrior(scales=(0.01, 0.02), weights=(0.5, 0.5))
    a = BayesianEngine().run_probability_analysis(
        DATA, lift_prior=prior, n_samples=10_000, seed=9)
    b = BayesianEngine().run_probability_analysis(
        DATA, lift_prior=prior, n_samples=10_000, seed=9)
    assert a[0].model_dump() == b[0].model_dump()


def test_top_up_keeps_arms_independent_of_their_position():
    prior = MixtureLiftPrior(scales=(0.01, 0.02), weights=(0.5, 0.5))
    e = BayesianEngine()
    three = ExperimentInput(visitors=[5000, 5000, 5000], conversions=[250, 280, 260])
    swapped = ExperimentInput(visitors=[5000, 5000, 5000], conversions=[250, 260, 280])
    a = e.run_probability_analysis(three, lift_prior=prior, n_samples=10_000, seed=2)
    b = e.run_probability_analysis(swapped, lift_prior=prior, n_samples=10_000, seed=2)
    assert a[0].prob_beat_control == pytest.approx(b[1].prob_beat_control, abs=1e-12)


def test_settings_echo_carries_the_mixture():
    prior = MixtureLiftPrior(scales=(0.01, 0.02), weights=(0.25, 0.75))
    r = BayesianEngine().run_probability_analysis(DATA, lift_prior=prior,
                                                  n_samples=10_000, seed=1)[0]
    echo = r.analysis_settings.lift_prior
    assert echo.scales == [0.01, 0.02] and echo.weights == [0.25, 0.75]
    assert echo.mean_log_lift == 0.0
    assert echo.std_log_lift == pytest.approx(prior.std_log_lift)
    assert r.analysis_settings.n_samples == 10_000
    assert json.loads(r.model_dump_json())[
                      "analysis_settings"]["lift_prior"]["scales"] == [0.01, 0.02]


def test_uplift_draws_and_projection_accept_a_mixture():
    prior = MixtureLiftPrior(scales=(0.01, 0.02), weights=(0.5, 0.5))
    e = BayesianEngine(seed=3)
    uplift = e.simulate_uplift_distributions(DATA, lift_prior=prior, n_samples=5_000)
    assert len(uplift) == 1 and uplift[0].shape == (5_000,)
    rows = e.run_monetary_projection(
        [5000, 5000], [250, 280],
        BusinessCaseInput(aovs={"A": 50.0, "B": 50.0}, runtime_days=14),
        variant_labels=["A", "B"], lift_prior=prior, n_simulations=5_000,
    )
    assert rows[0]["n_samples"] >= 5_000


# --- Facade and JSON ---

def test_facade_takes_a_fitted_prior():
    prior = estimate_lift_prior(past())
    opts = {"lift_prior": prior, "n_samples": 10_000, "seed": 3}
    res = analyze(["A", "B"], [5000, 5000], [250, 280], method="bayesian", options=opts)
    direct = BayesianEngine().run_probability_analysis(
        DATA, lift_prior=MixtureLiftPrior(prior.scales, prior.weights), n_samples=10_000, seed=3,
    )[0]
    assert res.comparisons[0].prob_beat_control == pytest.approx(
        direct.prob_beat_control)


def test_facade_takes_scales_and_weights_as_a_dict():
    opts = {"lift_prior": {"scales": [0.01, 0.02], "weights": [0.5, 0.5]},
            "n_samples": 10_000, "seed": 3}
    res = analyze(["A", "B"], [5000, 5000], [250, 280], method="bayesian", options=opts)
    lp = res.comparisons[0].analysis_settings.lift_prior
    assert lp.scales == [0.01, 0.02] and lp.mean_log_lift == 0.0
    assert lp.std_log_lift == pytest.approx(np.sqrt(0.5 * 0.01 ** 2 + 0.5 * 0.02 ** 2))


def test_mixture_round_trips_through_json():
    prior = estimate_lift_prior(past())
    back = from_json("MixtureLiftPrior", to_json(prior))
    assert back == prior
