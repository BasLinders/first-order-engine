"""foe.stats.boschloo_rare against SciPy and against its definition."""

import numpy as np
import pytest
from scipy.stats import beta, binom, fisher_exact

from foe.stats.boschloo_rare import GAMMA, boschloo_rare_p, fisher_p_values


def test_fisher_equals_scipy():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n1, n2 = (int(v) for v in 10 ** rng.uniform(0.5, 5, 2))
        a, b = rng.binomial(n1, 0.3 * rng.random()
                            ), rng.binomial(n2, 0.3 * rng.random())
        low, p = fisher_p_values(a + b, n1, n2)
        expected = fisher_exact([[a, n1 - a], [b, n2 - b]])[1]
        assert p[a - low] == pytest.approx(expected, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("x1, n1, x2, n2", [
    (0, 12, 5, 15), (1, 20, 7, 25), (6, 40, 0, 10), (18, 20, 11, 20), (2, 30, 3, 30)])
def test_against_the_definition(x1, n1, x2, n2):
    """The supremum over the confidence interval of the common rate, by brute force."""
    fisher = np.array([[fisher_exact([[a, n1 - a], [b, n2 - b]])[1] for b in range(n2 + 1)]
                       for a in range(n1 + 1)])
    region = fisher <= fisher[x1, x2] * (1 + 1e-7)
    x, n = x1 + x2, n1 + n2
    q = np.linspace(beta.ppf(GAMMA / 2, x, n - x + 1),
                    beta.ppf(1 - GAMMA / 2, x + 1, n - x), 2000)
    size = max(binom.pmf(np.arange(n1 + 1), n1, v) @ region @ binom.pmf(np.arange(n2 + 1), n2, v)
               for v in q)
    assert boschloo_rare_p(x1, n1, x2, n2) == pytest.approx(size + GAMMA, rel=2e-3)


def test_symmetry_and_edges():
    p = boschloo_rare_p(2, 20000, 4, 1000)
    assert p == boschloo_rare_p(
        4, 1000, 2, 20000) == boschloo_rare_p(996, 1000, 19998, 20000)
    assert boschloo_rare_p(0, 10, 0, 1000) == 1.0
    assert 0 < boschloo_rare_p(0, 10**7, 8, 10**7) < 0.01
    with pytest.raises(ValueError, match="impossible"):
        boschloo_rare_p(5, 4, 0, 10)


@pytest.mark.parametrize("n1, n2, events", [(2000, 2000, 6), (20000, 1000, 5), (20000, 1000, 20)])
def test_size_and_gain_over_fisher(n1, n2, events):
    """Exact, by enumeration: at most 1%, and closer to it than Fisher's test."""
    def rate(q1, q2, test):
        a, b = np.arange(45), np.arange(45)
        w = np.outer(binom.pmf(a, n1, q1), binom.pmf(b, n2, q2))
        return sum(w[i, j] for i, j in zip(*np.nonzero(w > 1e-7)) if test(i, j) < 0.01)

    def fisher(i, j):
        low, p = fisher_p_values(int(i + j), n1, n2)
        return p[i - low]

    def boschloo(i, j):
        return boschloo_rare_p(int(i), n1, int(j), n2)

    q = events / (n1 + n2)
    assert rate(q, q, fisher) < rate(q, q, boschloo) <= 0.01
