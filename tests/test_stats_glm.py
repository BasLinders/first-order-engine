"""
foe.stats.glm.binomial_glm against R 4.6.1:
glm(cbind(k, n - k) ~ ..., family = binomial,
    control = glm.control(epsilon = 1e-14, maxit = 100)).
"""

import itertools

import numpy as np
import pytest

from foe.stats.glm import binomial_glm

TOL = dict(rel=1e-8, abs=1e-12)

CELLS = np.array(list(itertools.product([0.0, 1.0], repeat=3)))
TRIALS = np.array([8120, 8410, 8730, 8005, 8650, 8300, 8890, 8215], dtype=float)
SUCCESSES = np.array([244, 281, 262, 290, 301, 268, 329, 301], dtype=float)


def test_main_effects_and_covariate_match_r():
    # ~ t1 + t2 + t3 + x, x = visitors / 1000: not saturated, deviance > 0.
    X = np.column_stack([np.ones(8), CELLS, TRIALS / 1000])
    fit = binomial_glm(X, SUCCESSES, TRIALS)
    r_coef = [-3.5062671304401833439, 0.0861741822530293217, 0.0695787589631754466,
              0.0528134543830956205, 0.0056363550601754462]
    r_se = [0.918200540151830280, 0.047379543797289529, 0.043678820136415560,
            0.059654862319537857, 0.108213297347127438]
    assert fit.params == pytest.approx(r_coef, **TOL)
    assert fit.bse == pytest.approx(r_se, rel=1e-7)
    assert fit.deviance == pytest.approx(6.4453957823923682, rel=1e-9)
    assert fit.converged and not fit.boundary and not fit.aliased.any()


def test_saturated_fit_is_the_closed_form():
    X = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=float)
    k = np.array([750, 810, 830, 960.0])
    n = np.array([25000, 24800, 25100, 24900.0])
    log_odds = np.log(k / (n - k))
    fit = binomial_glm(X, k, n)
    assert fit.params[3] == pytest.approx(
        log_odds[3] - log_odds[2] - log_odds[1] + log_odds[0], rel=1e-10)
    assert fit.bse[3] == pytest.approx(np.sqrt(np.sum(1 / k + 1 / (n - k))), rel=1e-10)
    assert fit.fitted == pytest.approx(k / n, rel=1e-10)


def test_aliased_columns_are_nan_and_do_not_affect_the_rest():
    X = np.column_stack([np.ones(8), CELLS, TRIALS / 1000])
    duplicate = np.column_stack([X[:, :2], X[:, 1], X[:, 2:]])  # t1 twice
    zero = np.column_stack([X, np.zeros(8)])
    full = binomial_glm(X, SUCCESSES, TRIALS)
    for Xa, where in ((duplicate, 2), (zero, 5)):
        fit = binomial_glm(Xa, SUCCESSES, TRIALS)
        assert np.flatnonzero(fit.aliased).tolist() == [where]
        assert np.isnan(fit.params[where]) and np.isnan(fit.bse[where])
        assert np.isnan(fit.cov[where]).all() and np.isnan(fit.cov[:, where]).all()
        kept = ~fit.aliased
        assert fit.params[kept] == pytest.approx(full.params, rel=1e-10)
        assert fit.bse[kept] == pytest.approx(full.bse, rel=1e-10)


def test_separation_stops_like_r():
    # R: converges (by its deviance test) after 21 iterations with the
    # fitted probability of the 0% cell numerically 0.
    X = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=float)
    fit = binomial_glm(X, [0, 810, 830, 960], [25000, 24800, 25100, 24900])
    assert fit.boundary
    assert fit.iterations == 21 and fit.converged
    assert fit.params[0] == pytest.approx(-31.819830032397935, rel=1e-6)
    assert np.all(np.isfinite(fit.bse)) and np.all(fit.bse > 1e4)


@pytest.mark.parametrize(
    "X, k, n",
    [
        (np.ones((2, 1)), [1, 2, 3], [5, 5, 5]),
        (np.ones((2, 1)), [1, 6], [5, 5]),
        (np.ones((2, 1)), [-1, 2], [5, 5]),
        (np.ones((2, 1)), [0, 0], [0, 5]),
        (np.array([[1.0], [np.nan]]), [1, 2], [5, 5]),
    ],
)
def test_rejects_invalid_input(X, k, n):
    with pytest.raises(ValueError):
        binomial_glm(X, k, n)
