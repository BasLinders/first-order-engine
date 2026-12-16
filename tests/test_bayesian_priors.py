"""
The Bayesian engine's priors after roadmap C1.15: history split between the arms
in proportion to their visitors, and the Monte Carlo standard error of the weighted
draws (docs/dev/derivations/bayesian-priors.md).
"""

import numpy as np
import pytest

from foe.bayesian import BayesianEngine, BetaPrior, History
from foe.bayesian.priors import arm_priors, mc_standard_error
from foe.core.models import BusinessCaseInput, ExperimentInput


def _data(visitors, conversions):
    return ExperimentInput(visitors=visitors, conversions=conversions)


# --- arm_priors ---

def test_without_history_every_arm_gets_the_beta_prior():
    a, b = arm_priors(BetaPrior(2.0, 3.0), None, [100, 400])
    assert a.tolist() == [2.0, 2.0] and b.tolist() == [3.0, 3.0]


def test_history_is_split_in_proportion_to_visitors():
    # k = 0.5 * 2,000 = 1,000 pseudo-observations at h = 0.03; shares 1/5 and 4/5.
    a, b = arm_priors(BetaPrior(), History(60, 2_000, 0.5), [1_000, 4_000])
    assert a == pytest.approx([1 + 0.03 * 200, 1 + 0.03 * 800])
    assert b == pytest.approx([1 + 0.97 * 200, 1 + 0.97 * 800])


def test_every_arm_gets_the_same_share_of_pseudo_observations_per_visitor():
    """kₐ / nₐ = k / N in every arm, so every arm moves the same fraction towards h."""
    visitors = [5_000, 1_250, 20_000]
    a, b = arm_priors(BetaPrior(), History(300, 10_000, 1.0), visitors)
    per_visitor = (a + b - 2) / np.array(visitors)
    assert per_visitor == pytest.approx(np.full(3, 10_000 / sum(visitors)))


@pytest.mark.parametrize("history", [History(0, 0, 0.5), History(30, 1_000, 0.0)])
def test_empty_or_zero_weight_history_adds_nothing(history):
    a, b = arm_priors(BetaPrior(), history, [100, 100])
    assert a.tolist() == [1.0, 1.0] and b.tolist() == [1.0, 1.0]


def test_no_visitors_yet_shares_the_history_equally():
    a, b = arm_priors(BetaPrior(), History(30, 1_000, 1.0), [0, 0])
    assert a == pytest.approx([16.0, 16.0]) and b == pytest.approx([486.0, 486.0])


@pytest.mark.parametrize("kwargs, match", [
    (dict(conversions=1, visitors=-1), "visitors"),
    (dict(conversions=-1, visitors=10), "conversions"),
    (dict(conversions=20, visitors=10), "cannot exceed"),
    (dict(conversions=1, visitors=10, weight=1.5), "weight"),
])
def test_history_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        History(**kwargs)


# --- The engine with history ---

def test_drift_since_the_history_favours_neither_arm():
    """
    True rate 2.7% in both arms, history at 3% with 10,000 pseudo-observations,
    1 : 4 split. Today's shared prior pulls the smaller arm further towards 3%;
    the split prior moves both arms alike, so P stays near the no-history value.
    """
    data = _data([50_000, 12_500], [1_350, 338])
    engine = BayesianEngine()
    none = engine.run_probability_analysis(data, seed=5)[0].prob_beat_control
    split = engine.run_probability_analysis(
        data, seed=5, history=History(300, 10_000, 1.0)
    )[0].prob_beat_control
    shared = engine.run_probability_analysis(
        data, seed=5, beta_prior=BetaPrior(301.0, 9_701.0)
    )[0].prob_beat_control
    assert abs(split - none) < 0.02
    assert shared - none > 0.1


def test_history_is_reported_and_echoed():
    history = History(300, 10_000, 0.5)
    r = BayesianEngine().run_probability_analysis(
        _data([4_000, 1_000], [120, 30]), seed=1, n_samples=2_000, history=history
    )[0]
    a, b = arm_priors(BetaPrior(), history, [4_000, 1_000])
    assert r.prior_alphas == pytest.approx(a.tolist())
    assert r.prior_betas == pytest.approx(b.tolist())
    echoed = r.analysis_settings.history
    assert (echoed.conversions, echoed.visitors, echoed.weight) == (300, 10_000, 0.5)
    assert r.analysis_settings.beta_prior.alpha == 1.0


def test_no_history_is_echoed_as_none_and_flat_priors_reported():
    r = BayesianEngine().run_probability_analysis(_data([100, 100], [5, 7]), seed=1,
                                                  n_samples=1_000)[0]
    assert r.analysis_settings.history is None
    assert r.prior_alphas == [1.0, 1.0] and r.prior_betas == [1.0, 1.0]


def test_monetary_projection_and_uplift_draws_take_history():
    engine = BayesianEngine(seed=2)
    history = History(300, 10_000, 1.0)
    rows = engine.run_monetary_projection(
        visitors=[20_000, 5_000], conversions=[540, 135],
        biz_case=BusinessCaseInput(aovs={"A": 50.0, "B": 50.0}, runtime_days=14,
                                   projection_period=30),
        variant_labels=["A", "B"], n_simulations=20_000, history=history,
    )
    assert 0.3 < rows[0]["prob_beat_control"] < 0.7
    assert rows[0]["prob_beat_control_mc_se"] > 0
    assert rows[0]["prob_best_overall_mc_se"] > 0
    draws = engine.simulate_uplift_distributions(
        _data([20_000, 5_000], [540, 135]), n_samples=5_000, history=history
    )
    assert abs(np.median(draws[0])) < 0.05


# --- Monte Carlo standard error ---

def test_standard_error_with_uniform_weights_is_the_binomial_one():
    rng = np.random.default_rng(0)
    f = (rng.random(10_000) < 0.3).astype(float)
    w = np.full(10_000, 1e-4)
    p = f.mean()
    assert mc_standard_error(w, f) == pytest.approx(np.sqrt(p * (1 - p) / 10_000))


def test_standard_error_exceeds_kish_under_a_prior_the_data_contradict():
    """
    The calibration note's worst margin case (20,000 visitors an arm, 1,000 against 900
    conversions, +10% narrow lift prior): the spread over seeds is 0.00135 there and
    the Kish form implies 0.00079. Owen's eq. (9.9) is well above the Kish form.
    """
    from foe.bayesian import get_lift_prior
    r = BayesianEngine().run_probability_analysis(
        _data([20_000, 20_000], [1_000, 900]), seed=4,
        lift_prior=get_lift_prior(10.0, "narrow"),
    )[0]
    p = r.prob_beat_control
    kish = np.sqrt(p * (1 - p) / r.effective_sample_size)
    assert r.prob_beat_control_mc_se > 1.4 * kish
    assert r.prob_beat_control_mc_se == pytest.approx(0.00135, rel=0.15)


def test_results_carry_standard_errors():
    r = BayesianEngine().run_probability_analysis(_data([1_000, 1_000, 1_000], [30, 40, 35]),
                                                  seed=1, n_samples=10_000)
    for row in r:
        assert 0 < row.prob_beat_control_mc_se < 0.01
        assert 0 < row.prob_being_best_mc_se < 0.01


def test_a_certain_event_has_zero_standard_error():
    r = BayesianEngine().run_probability_analysis(_data([10_000, 10_000], [100, 900]),
                                                  seed=1, n_samples=5_000)[0]
    assert r.prob_beat_control == 1.0 and r.prob_beat_control_mc_se == 0.0
