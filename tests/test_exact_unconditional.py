"""
Exact unconditional score intervals (foe.stats.exact_unconditional; roadmap item C1.10, second
step). Derivation and decisions: docs/dev/derivations/boschloo-intervals.md.
"""

import math

import numpy as np
import pytest

from foe.core.models import AlternativeHypothesis, ExperimentInput
from foe.frequentist import BoschlooEngine
from foe.frequentist.confidence import compute_exact_intervals
from foe.stats import exact_unconditional as eu
from foe.stats.distributions import norm

DIFF, RATIO = eu.DIFFERENCE, eu.RATIO

# Agresti & Min (2001), Table 3: Chan-Zhang interval for p1 - p2, 95%, n1 = n2 = 10.
TABLE_3 = {
    (5, 0): (0.118, 0.813),
    (5, 1): (-0.020, 0.741),
    (5, 2): (-0.146, 0.671),
    (5, 3): (-0.256, 0.601),
    (5, 4): (-0.369, 0.539),
    (5, 5): (-0.456, 0.456),
    (2, 0): (-0.129, 0.556),
    (2, 1): (-0.280, 0.464),
    (2, 2): (-0.386, 0.386),
    (2, 3): (-0.490, 0.309),
    (2, 4): (-0.585, 0.229),
}


@pytest.mark.parametrize("table, limits", TABLE_3.items())
def test_reproduces_agresti_min_table_3(table, limits):
    low, high = eu.interval(table[0], 10, table[1], 10, DIFF, 0.05, "two-sided")
    assert low == pytest.approx(limits[0], abs=5e-4)
    assert high == pytest.approx(limits[1], abs=5e-4)


def _brute_region(n1, n2, theta, kind, t_obs, upper):
    t = eu.score(np.arange(n1 + 1)[:, None], n1, np.arange(n2 + 1)[None, :], n2, theta, kind)
    tol = eu.TIE_TOL * max(1.0, abs(t_obs))
    return (t >= t_obs - tol) if upper else (t <= t_obs + tol)


@pytest.mark.parametrize("n1, n2", [(5, 20), (20, 5), (30, 30), (100, 400), (400, 100)])
def test_staircase_region_equals_all_tables(n1, n2):
    rng = np.random.default_rng(n1 * 1000 + n2)
    x2_axis = np.arange(n2 + 1)[None, :]
    for _ in range(12):
        kind = DIFF if rng.random() < 0.5 else RATIO
        theta = rng.uniform(-0.9, 0.9) if kind == DIFF else math.exp(rng.uniform(-4, 4))
        a, b = int(rng.integers(0, n1 + 1)), int(rng.integers(0, n2 + 1))
        t_obs = float(eu.score(a, n1, b, n2, theta, kind))
        for upper in (True, False):
            cut = eu.region_cut(n1, n2, theta, kind, t_obs, upper)[:, None]
            stair = (x2_axis < cut) if upper else (x2_axis >= cut)
            np.testing.assert_array_equal(stair, _brute_region(n1, n2, theta, kind, t_obs, upper))


@pytest.mark.parametrize(
    "x1, n1, x2, n2, theta, kind",
    [(9, 100, 20, 400, 0.01, DIFF), (30, 400, 4, 100, 1.3, RATIO), (3, 20, 9, 80, -0.1, DIFF)],
)
def test_supremum_not_below_dense_grid(x1, n1, x2, n2, theta, kind):
    t_obs = float(eu.score(x1, n1, x2, n2, theta, kind))
    lo, hi = eu.nuisance_range(theta, kind)
    q = np.linspace(lo, hi, 5000)
    p1 = np.clip(q + theta if kind == DIFF else q * theta, 0.0, 1.0)
    log_c1 = eu._log_choose(n1)
    log_c2 = eu._log_choose(n2)
    for upper in (True, False):
        region = _brute_region(n1, n2, theta, kind, t_obs, upper).astype(float)
        b1 = eu._pmf_rows(log_c1, p1)
        b2 = eu._pmf_rows(log_c2, q)
        dense = float(((b1 @ region) * b2).sum(axis=1).max())
        found = eu.tail(x1, n1, x2, n2, theta, kind, upper)
        assert found >= dense * (1 - 1e-9)
        assert found <= dense * (1 + 1e-3)


@pytest.mark.parametrize("kind", [DIFF, RATIO])
@pytest.mark.parametrize("x1, n1, x2, n2", [(5, 40, 20, 160), (4, 20, 1, 5), (30, 160, 4, 40)])
def test_tail_at_limits_equals_level(kind, x1, n1, x2, n2):
    low, high = eu.interval(x1, n1, x2, n2, kind, 0.05, "two-sided")
    to_u = (lambda t: t) if kind == DIFF else math.log
    from_u = (lambda u: u) if kind == DIFF else math.exp
    for limit, upper, outward in ((low, True, -1.0), (high, False, 1.0)):
        u = to_u(limit)
        assert eu.tail(x1, n1, x2, n2, limit, kind, upper) > 0.025
        outside = from_u(u + outward * 3 * eu.BISECT_XTOL)
        assert eu.tail(x1, n1, x2, n2, outside, kind, upper) <= 0.025


@pytest.mark.parametrize("x1, n1, x2, n2", [(5, 40, 20, 160), (4, 20, 1, 5), (0, 30, 3, 30)])
def test_swapping_arms_mirrors_the_difference_and_inverts_the_ratio(x1, n1, x2, n2):
    d = eu.interval(x1, n1, x2, n2, DIFF, 0.05, "two-sided")
    d_swap = eu.interval(x2, n2, x1, n1, DIFF, 0.05, "two-sided")
    assert d_swap == pytest.approx((-d[1], -d[0]), abs=1e-6)
    r = eu.interval(x1, n1, x2, n2, RATIO, 0.05, "two-sided")
    r_swap = eu.interval(x2, n2, x1, n1, RATIO, 0.05, "two-sided")
    inverted = (1 / r[1] if r[1] > 0 else math.inf, 1 / r[0] if r[0] > 0 else math.inf)
    assert r_swap[0] == pytest.approx(inverted[0], rel=1e-5)
    assert r_swap[1] == pytest.approx(inverted[1], rel=1e-5)


@pytest.mark.parametrize("kind", [DIFF, RATIO])
def test_one_sided_bounds_equal_two_sided_limits_at_twice_alpha(kind):
    two = eu.interval(5, 40, 20, 160, kind, 0.10, "two-sided")
    greater = eu.interval(5, 40, 20, 160, kind, 0.05, "greater")
    less = eu.interval(5, 40, 20, 160, kind, 0.05, "less")
    assert greater[0] == pytest.approx(two[0], abs=1e-12)
    assert less[1] == pytest.approx(two[1], abs=1e-12)
    assert greater[1] == (1.0 if kind == DIFF else math.inf)
    assert less[0] == (-1.0 if kind == DIFF else 0.0)


def test_zero_counts():
    # No challenger conversions: the ratio's lower limit is 0; none in the control: the
    # upper limit is inf. Both arms at 0: the difference interval still holds 0.
    r = eu.interval(0, 30, 3, 30, RATIO, 0.05, "two-sided")
    assert r[0] == 0.0 and 0.0 < r[1] < math.inf
    r = eu.interval(3, 30, 0, 30, RATIO, 0.05, "two-sided")
    assert 0.0 < r[0] < math.inf and r[1] == math.inf
    d = eu.interval(0, 30, 0, 30, DIFF, 0.05, "two-sided")
    assert d[0] < 0.0 < d[1]
    r = eu.interval(0, 30, 0, 30, RATIO, 0.05, "two-sided")
    assert r == (0.0, math.inf)


def test_wider_than_the_score_interval_with_small_arms():
    from foe.stats.score import score_interval_difference

    z = float(norm.isf(0.025))
    s_low, s_high = score_interval_difference(4, 20, 1, 5, z)
    low, high = eu.interval(4, 20, 1, 5, DIFF, 0.05, "two-sided")
    assert high - low > s_high - s_low


def test_engine_reports_exact_intervals_for_each_alternative():
    data = dict(visitors=[30, 30], conversions=[2, 9])
    for alternative in AlternativeHypothesis:
        (r,) = BoschlooEngine().run(ExperimentInput(**data, alternative=alternative))
        ci_diff, ci_rel = compute_exact_intervals(2, 30, 9, 30, r.alpha, alternative)
        assert r.ci_diff == pytest.approx(ci_diff)
        assert r.ci_relative == pytest.approx(ci_rel)
        assert r.ci_method == r.ci_relative_method == "exact_unconditional_score"
