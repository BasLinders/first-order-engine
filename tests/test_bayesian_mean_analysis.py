"""Bayesian model for means (roadmap B2; docs/dev/derivations/sequential-means.md, section 6)."""

import numpy as np
import pandas as pd
import pytest
from scipy import integrate
from scipy.stats import normaltest, t as student_t

from foe.bayesian import (
    BayesianEngine,
    BetaPrior,
    LiftPrior,
    MixtureLiftPrior,
    NormalInverseGammaPrior,
)
from foe.bayesian.means import (
    SUM_COLUMNS,
    choose_route,
    draw_mean_variance,
    log_mean_draws,
    looks_lognormal,
    posterior,
    stats_from_sums,
    stats_from_values,
)
from foe.continuous import lognormal
from foe.continuous.engine import _settings as continuous_settings
from foe.continuous.paths import looks_lognormal as rows_look_lognormal
from foe.core.models import AnalysisUnit, ContinuousMetricConfig, MeanRoute, RiskFlag
from foe.stats.goodness_of_fit import dagostino_k2

PER_VISITOR = AnalysisUnit.PER_VISITOR
PER_TRANSACTION = AnalysisUnit.PER_TRANSACTION


def _visitors(rng, n, shape=1.0, buy=0.05, scale=1.0):
    pos = rng.random(n) < buy
    return np.where(pos, scale * rng.lognormal(-0.5 * shape * shape, shape, n), 0.0)


def _rows(arms, col="y"):
    return pd.concat(
        [pd.DataFrame({"variant": label, col: y}) for label, y in arms.items()],
        ignore_index=True,
    )


def _sums(y, unit=PER_VISITOR):
    y = np.asarray(y, dtype=float)
    if unit == PER_TRANSACTION:
        y = y[y != 0]
    pos = y[y > 0]
    logs = np.log(pos)
    return dict(zip(SUM_COLUMNS, [
        y.size, pos.size, int(np.sum(y < 0)), y.sum(), (y * y).sum(),
        *[(logs ** j).sum() for j in range(1, 5)],
    ]))


def _sum_frame(arms, unit=PER_VISITOR):
    return pd.DataFrame([dict(variant_name=k, **_sums(v, unit)) for k, v in arms.items()])


@pytest.fixture
def lognormal_arms():
    """Arms that pass the lognormality check (about 5% of such draws do not)."""
    rng = np.random.default_rng(4)
    return {"Control": _visitors(rng, 20_000), "B": _visitors(rng, 20_000, scale=1.1)}


# --------------------------------------------------------------------------------------------
# Statistics, the lognormality check and the route
# --------------------------------------------------------------------------------------------


def test_k2_from_moments_is_scipys_normaltest():
    rng = np.random.default_rng(1)
    for n in (8, 30, 2_000):
        for x in (rng.normal(size=n), rng.standard_exponential(n)):
            a = stats_from_values(np.exp(x), PER_TRANSACTION)
            k2, p = dagostino_k2(n, a.log_skewness, a.log_kurtosis)
            ref = normaltest(x)
            assert k2 == pytest.approx(ref.statistic, rel=1e-9)
            assert p == pytest.approx(ref.pvalue, rel=1e-8, abs=1e-300)
    with pytest.raises(ValueError, match="8 values"):
        dagostino_k2(7, 0.0, 3.0)


def test_sums_give_the_statistics_of_the_values(lognormal_arms):
    for unit in (PER_VISITOR, PER_TRANSACTION):
        y = lognormal_arms["B"]
        a = stats_from_values(y, unit)
        b = stats_from_sums(_sums(y, unit), unit)
        assert (a.units, a.positive, a.negative) == (b.units, b.positive, b.negative)
        for f in ("mean", "variance", "log_mean", "log_variance", "log_skewness",
                  "log_kurtosis"):
            assert getattr(b, f) == pytest.approx(getattr(a, f), rel=1e-8), f
    assert stats_from_values(lognormal_arms["B"], PER_TRANSACTION).units == \
        stats_from_values(lognormal_arms["B"], PER_VISITOR).positive


def test_the_route_rule_is_the_continuous_engines():
    rng = np.random.default_rng(5)
    cases = [
        [_visitors(rng, 2_000), _visitors(rng, 2_000)],  # lognormal
        [rng.exponential(size=300), rng.exponential(size=300)],  # logs skewed
        [np.r_[_visitors(rng, 2_000), -1.0], _visitors(rng, 2_000)],  # a refund
        [np.r_[np.zeros(50), np.exp(rng.normal(size=7))],
                        _visitors(rng, 2_000)],  # 7 buyers
        [np.r_[np.zeros(50), np.full(9, 2.0)], _visitors(rng, 2_000)],  # logs all equal
    ]
    seen = set()
    for groups in cases:
        expected = rows_look_lognormal(groups)
        stats = [stats_from_values(g, PER_VISITOR) for g in groups]
        assert looks_lognormal(stats) == expected
        sums = [stats_from_sums(_sums(g), PER_VISITOR) for g in groups]
        assert looks_lognormal(sums) == expected
        seen.add(expected)
    assert seen == {True, False}


def test_route_needs_and_refusals():
    rng = np.random.default_rng(6)
    good = stats_from_values(_visitors(rng, 2_000), PER_VISITOR)
    refund = stats_from_values(np.r_[_visitors(rng, 2_000), -3.0], PER_VISITOR)
    labels = ["Control", "B"]
    assert choose_route([good, refund], labels, None, None) == MeanRoute.NORMAL
    with pytest.raises(ValueError, match="negative values"):
        choose_route([good, refund], labels, MeanRoute.LOGNORMAL, None)
    one = stats_from_values([0.0, 0.0, 4.0], PER_VISITOR)
    with pytest.raises(ValueError, match="at least 2 positive values"):
        choose_route([good, one], labels, MeanRoute.LOGNORMAL, None)
    prior = NormalInverseGammaPrior(0.0, 1.0, 1.0, 1.0)
    assert choose_route([good, one], labels, MeanRoute.LOGNORMAL,
                        prior) == MeanRoute.LOGNORMAL
    with pytest.raises(ValueError, match="pass route="):
        choose_route([good, good], labels, None, prior)
    single = stats_from_values([3.0], PER_VISITOR)
    with pytest.raises(ValueError, match="at least 2 units"):
        choose_route([good, single], labels, MeanRoute.NORMAL, None)
    assert choose_route([good, single], labels, MeanRoute.NORMAL,
                        prior) == MeanRoute.NORMAL


def test_inconsistent_sums_are_refused():
    s = _sums([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="exceed units"):
        stats_from_sums({**s, "positive_units": 4}, PER_VISITOR)
    with pytest.raises(ValueError, match="whole number"):
        stats_from_sums({**s, "units": 2.5}, PER_VISITOR)
    with pytest.raises(ValueError, match="positive_units \\+ negative_units"):
        stats_from_sums(s, PER_TRANSACTION)
    assert stats_from_sums(
        _sums([0.0, 1.0, 2.0], PER_TRANSACTION), PER_TRANSACTION).units == 2


def test_normal_inverse_gamma_prior_is_checked():
    with pytest.raises(ValueError, match="kappa0"):
        NormalInverseGammaPrior(0.0, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="sigma0_sq"):
        NormalInverseGammaPrior(0.0, 1.0, 1.0, -1.0)
    with pytest.raises(ValueError, match="mu0"):
        NormalInverseGammaPrior(np.nan, 1.0, 1.0, 1.0)


# --------------------------------------------------------------------------------------------
# Posteriors
# --------------------------------------------------------------------------------------------


def test_reference_prior_gives_t_around_the_sample_mean():
    """kappa0 = 0, nu0 = -1: the mean is t(n - 1) around ybar with scale s / sqrt(n)."""
    n, ybar, s2 = 12, 3.0, 4.0
    params = posterior(n, ybar, s2, None)
    assert params == (ybar, n, n - 1, (n - 1) * s2)
    mu, _ = draw_mean_variance(np.random.default_rng(0), params, 400_000)
    q = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
    expected = student_t.ppf(q, n - 1, loc=ybar, scale=np.sqrt(s2 / n))
    np.testing.assert_allclose(np.quantile(mu, q), expected, atol=0.02)


def test_conjugate_posterior_is_gelmans_3_7():
    prior = NormalInverseGammaPrior(mu0=1.0, kappa0=4.0, nu0=6.0, sigma0_sq=2.0)
    n, ybar, s2 = 10, 2.5, 3.0
    mu_n, kappa_n, nu_n, nu_s2 = posterior(n, ybar, s2, prior)
    assert mu_n == pytest.approx((4 * 1 + 10 * 2.5) / 14)
    assert (kappa_n, nu_n) == (14, 16)
    assert nu_s2 == pytest.approx(6 * 2 + 9 * 3 + 4 * 10 / 14 * 1.5 ** 2)
    mu, _ = draw_mean_variance(np.random.default_rng(
        1), (mu_n, kappa_n, nu_n, nu_s2), 400_000)
    q = np.array([0.05, 0.5, 0.95])
    expected = student_t.ppf(q, nu_n, loc=mu_n, scale=np.sqrt(nu_s2 / nu_n / kappa_n))
    np.testing.assert_allclose(np.quantile(mu, q), expected, atol=0.01)


def test_hurdle_draws_are_the_lognormal_tests_generalized_variable():
    """Per transaction under the reference prior, mu + sigma^2 / 2 is Krishnamoorthy and
    Mathew's variable, draw for draw from the same stream."""
    x = np.random.default_rng(2).lognormal(0.3, 1.2, 60)
    arm = stats_from_values(x, PER_TRANSACTION)
    ours = log_mean_draws(np.random.default_rng(9), arm, PER_TRANSACTION, None, BetaPrior(),
                          lognormal.DRAWS)
    _, _, theirs = lognormal._draws(np.random.default_rng(9), x, PER_TRANSACTION)
    np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-12)


def test_prob_beat_control_on_the_route_normal_is_the_t_integral():
    """With a flat lift prior the engine's P(beat control) is P(t_1 > t_0) of the two
    marginal t posteriors, by quadrature."""
    rng = np.random.default_rng(4)
    arms = {"Control": rng.normal(10.0, 3.0, 40), "B": rng.normal(11.0, 4.0, 25)}
    (r,) = BayesianEngine().run_mean_analysis(
        _rows(arms), "y", "Control", group_col="variant", unit=PER_TRANSACTION,
        route=MeanRoute.NORMAL, lift_prior=LiftPrior(0.0, 1e6), n_samples=400_000, seed=3,
    )
    t0, t1 = (student_t(len(v) - 1, loc=v.mean(), scale=v.std(ddof=1) / np.sqrt(len(v)))
              for v in arms.values())
    exact = integrate.quad(lambda m: t1.pdf(m) * t0.cdf(m), - \
                           np.inf, np.inf, epsabs=1e-12)[0]
    assert r.prob_beat_control == pytest.approx(
        exact, abs=4 * r.prob_beat_control_mc_se)
    assert r.route == MeanRoute.NORMAL


# --------------------------------------------------------------------------------------------
# The engine
# --------------------------------------------------------------------------------------------


def test_rows_and_sums_agree(lognormal_arms):
    engine = BayesianEngine()
    (a,) = engine.run_mean_analysis(_rows(lognormal_arms), "y", "Control", group_col="variant",
                                    n_samples=50_000, seed=1)
    (b,) = engine.run_mean_analysis_from_sums(_sum_frame(lognormal_arms), "Control",
                                              n_samples=50_000, seed=1)
    assert a.route == b.route == MeanRoute.LOGNORMAL
    assert b.prob_beat_control == pytest.approx(a.prob_beat_control, abs=0.02)
    assert b.expected_uplift == pytest.approx(a.expected_uplift, rel=0.05)
    assert a.prior_alphas == [1.0, 1.0] and a.analysis_settings.beta_prior.alpha == 1.0
    assert a.analysis_settings.route == MeanRoute.LOGNORMAL
    assert a.analysis_settings.unit == PER_VISITOR
    assert a.analysis_settings.mean_prior is None
    assert "higher mean y per visitor" in a.conclusion
    assert "higher mean per visitor" in b.conclusion


def test_a_clear_lift_is_found(lognormal_arms):
    arms = dict(lognormal_arms)
    arms["B"] = arms["B"] * 1.4
    (r,) = BayesianEngine().run_mean_analysis(_rows(arms), "y", "Control", group_col="variant",
                                              n_samples=20_000, seed=2)
    assert r.prob_beat_control > 0.99 and r.expected_uplift > 0.01 > r.expected_loss
    assert r.conclusion.startswith("Likely better")


def test_seed_order_and_labels_do_not_change_an_arms_draws(lognormal_arms):
    rng = np.random.default_rng(8)
    arms = {**lognormal_arms, "C": _visitors(rng, 20_000)}
    engine = BayesianEngine()
    first = engine.run_mean_analysis_from_sums(_sum_frame(arms), "Control", n_samples=20_000,
                                               seed=11)
    again = engine.run_mean_analysis_from_sums(
        _sum_frame(arms), "Control", seed=first[0].analysis_settings.seed, n_samples=20_000
    )
    assert [r.model_dump() for r in again] == [r.model_dump() for r in first]
    swapped = {"Control": arms["Control"], "Z": arms["C"], "Y": arms["B"]}
    other = engine.run_mean_analysis_from_sums(_sum_frame(swapped), "Control", n_samples=20_000,
                                               seed=11)
    by_label = {r.variant_label: r.prob_beat_control for r in other}
    assert by_label["Y"] == first[0].prob_beat_control
    assert by_label["Z"] == first[1].prob_beat_control
    assert sum(r.prob_being_best for r in first) <= 1.0
    assert "one of 2 challengers" in first[0].conclusion


def test_the_input_hash_is_the_continuous_engines(lognormal_arms):
    df = _rows(lognormal_arms)
    (r,) = BayesianEngine().run_mean_analysis(df, "y", "Control", group_col="variant",
                                              n_samples=1_000, seed=1)
    config = ContinuousMetricConfig(kpi="y", group_col="variant", control_label="Control",
                                    unit=PER_VISITOR)
    assert r.analysis_settings.input_hash == continuous_settings(
        df, config, None).input_hash
    renamed = df.assign(variant=df["variant"].map({"Control": "A", "B": "Q"}))
    (s,) = BayesianEngine().run_mean_analysis(renamed, "y", "A", group_col="variant",
                                              n_samples=1_000, seed=1)
    assert s.analysis_settings.input_hash == r.analysis_settings.input_hash


def test_values_that_are_not_lognormal_take_the_route_normal():
    rng = np.random.default_rng(12)
    arms = {"Control": np.r_[_visitors(rng, 5_000), -2.0], "B": _visitors(rng, 5_000)}
    (r,) = BayesianEngine().run_mean_analysis(_rows(arms), "y", "Control", group_col="variant",
                                              n_samples=10_000, seed=1)
    assert r.route == MeanRoute.NORMAL
    assert r.prior_alphas is None and r.analysis_settings.beta_prior is None


def test_a_prior_with_its_route():
    rng = np.random.default_rng(13)
    arms = {"Control": rng.normal(5.0, 1.0, 6), "B": rng.normal(5.0, 1.0, 6)}
    prior = NormalInverseGammaPrior(mu0=5.0, kappa0=1_000.0, nu0=1_000.0, sigma0_sq=1.0)
    (r,) = BayesianEngine().run_mean_analysis(
        _rows(arms), "y", "Control", group_col="variant", unit=PER_TRANSACTION,
        route=MeanRoute.NORMAL, mean_prior=prior, n_samples=20_000, seed=1,
    )
    assert 0.3 < r.prob_beat_control < 0.7  # the prior holds both means near 5
    assert r.analysis_settings.mean_prior.kappa0 == 1_000.0
    assert RiskFlag.ORDERS_NOT_CLUSTERED in r.risk_flags


def test_per_transaction_drops_zero_values():
    rng = np.random.default_rng(14)
    a, b = rng.lognormal(0, 1, 300), rng.lognormal(0, 1, 300)
    engine = BayesianEngine()
    (with_zeros,) = engine.run_mean_analysis(
        _rows({"Control": np.r_[a, np.zeros(500)], "B": b}), "y", "Control",
        group_col="variant", unit=PER_TRANSACTION, n_samples=5_000, seed=4,
    )
    (without,) = engine.run_mean_analysis(
        _rows({"Control": a, "B": b}), "y", "Control", group_col="variant",
        unit=PER_TRANSACTION, n_samples=5_000, seed=4,
    )
    assert with_zeros.prob_beat_control == without.prob_beat_control
    assert with_zeros.route == MeanRoute.LOGNORMAL


def test_no_positive_mean_is_refused():
    arms = {"Control": np.zeros(100), "B": np.zeros(100)}
    with pytest.raises(ValueError, match="positive mean in every arm"):
        BayesianEngine().run_mean_analysis(_rows(arms), "y", "Control", group_col="variant",
                                           n_samples=1_000, seed=1)


def test_a_narrow_lift_prior_against_the_data_is_flagged(lognormal_arms):
    arms = dict(lognormal_arms)
    arms["B"] = arms["B"] * 2.0
    (r,) = BayesianEngine().run_mean_analysis(
        _rows(arms), "y", "Control", group_col="variant", lift_prior=LiftPrior(0.0, 0.01),
        n_samples=20_000, seed=1,
    )
    assert RiskFlag.LOW_EFFECTIVE_SAMPLE_SIZE in r.risk_flags


def test_a_mixture_lift_prior_adds_draws(lognormal_arms):
    prior = MixtureLiftPrior(scales=(0.01, 0.05), weights=(0.5, 0.5))
    (r,) = BayesianEngine().run_mean_analysis(
        _rows(lognormal_arms), "y", "Control", group_col="variant", lift_prior=prior,
        n_samples=2_000, seed=1,
    )
    assert r.n_samples > 2_000 or r.prob_beat_control_mc_se <= 0.005
    assert r.analysis_settings.lift_prior.scales == [0.01, 0.05]


def test_input_checks(lognormal_arms):
    engine = BayesianEngine()
    df = _rows(lognormal_arms)
    with pytest.raises(ValueError, match="Column 'z'"):
        engine.run_mean_analysis(df, "z", "Control", group_col="variant")
    with pytest.raises(ValueError, match="control_label 'X'"):
        engine.run_mean_analysis(df, "y", "X", group_col="variant")
    with pytest.raises(ValueError, match="2\\+ variants"):
        engine.run_mean_analysis(df[df.variant == "Control"], "y", "Control",
                                 group_col="variant")
    sums = _sum_frame(lognormal_arms)
    with pytest.raises(ValueError, match="no column"):
        engine.run_mean_analysis_from_sums(
            sums.drop(columns="sum_log_fourth"), "Control")
    with pytest.raises(ValueError, match="one row per variant"):
        engine.run_mean_analysis_from_sums(pd.concat([sums, sums]), "Control")
