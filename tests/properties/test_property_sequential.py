"""
Properties of the sequential methods of analyze(): sequential (mSPRT) and group_sequential
(roadmap C1.4, docs/dev/design/property-tests.md sections 3 and 6).
"""

import datetime as dt

import pytest
from hypothesis import given
from hypothesis import strategies as st

from _strategies import MIRROR, assert_fields, assert_sane, close, counts, labels
from foe import analyze
from foe.analysis import GroupSequentialOptions, SequentialOptions
from foe.core.models import SequentialDataPoint

DAY0 = dt.date(2026, 1, 5)
OPTIONS = {
    "sequential": SequentialOptions(tau=0.0001, max_visitors=400_000),
    "group_sequential": GroupSequentialOptions(max_visitors=400_000),
}
METHODS = list(OPTIONS)


@st.composite
def looks(draw, min_arms=2, max_arms=4):
    """(names, final visitors, final conversions, looks): cumulative counts at 1-5 dates."""
    n, x = draw(counts(min_arms=min_arms, max_arms=max_arms, min_visitors=20))
    names = labels(len(n))
    days = draw(st.integers(1, 5))
    out = []
    for k in range(days):
        share = (k + 1) / days
        for label, m, y in zip(names, n, x):
            seen = max(1, round(m * share))
            out.append(SequentialDataPoint(date=DAY0 + dt.timedelta(days=k), variant_name=label,
                                           visitors=seen, conversions=min(seen, round(y * share))))
    return names, n, x, out


def _run(method, names, n, x, points):
    return analyze(names, n, x, method=method, looks=points, options=OPTIONS[method])


def _look_fields(method):
    if method == "sequential":
        return ["visitors", "conversions", "control_visitors", "control_conversions", "llr",
                "upper_bound", "lower_bound", "observed_diff", "power", "status"]
    return ["visitors", "conversions", "control_visitors", "control_conversions",
            "information_fraction", "z_score", "alpha_spent", "z_bound", "status"]


def _same_trajectory(a, b, method, rel=0.0):
    assert len(a.looks) == len(b.looks)
    for la, lb in zip(a.looks, b.looks):
        assert la.measurement_date == lb.measurement_date
        assert_fields(la, lb, _look_fields(method), rel=rel,
                      abs_tol=0.0 if rel == 0.0 else 1e-12)


# --------------------------------------------------------------------- #
#  Invariance
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("method", METHODS)
@given(data=looks(), order=st.randoms(use_true_random=False))
def test_looks_in_any_order_give_the_same_trajectories(method, data, order):
    names, n, x, points = data
    shuffled = list(points)
    order.shuffle(shuffled)
    base = _run(method, names, n, x, points)
    moved = _run(method, names, n, x, shuffled)
    for a, b in zip(base.comparisons, moved.comparisons):
        assert a.variant_name == b.variant_name
        _same_trajectory(a, b, method)


@pytest.mark.parametrize("method", METHODS)
@given(data=looks(min_arms=3), order=st.randoms(use_true_random=False))
def test_reordering_challengers_keeps_each_trajectory(method, data, order):
    names, n, x, points = data
    perm = [0] + order.sample(range(1, len(n)), len(n) - 1)
    base = _run(method, names, n, x, points)
    moved = _run(method, [names[i] for i in perm], [n[i] for i in perm], [x[i] for i in perm],
                 points)
    by_name = {c.variant_name: c for c in moved.comparisons}
    for a in base.comparisons:
        _same_trajectory(a, by_name[a.variant_name], method)


# --------------------------------------------------------------------- #
#  Symmetry
# --------------------------------------------------------------------- #

@given(data=looks(min_arms=2, max_arms=2))
def test_group_sequential_swap_mirrors_z_at_every_look(data):
    names, n, x, points = data
    a = _run("group_sequential", names, n, x, points).comparisons[0]
    b = _run("group_sequential", names[::-1], n[::-1], x[::-1], points).comparisons[0]
    assert len(a.looks) == len(b.looks)
    for la, lb in zip(a.looks, b.looks):
        assert close(la.z_score, -lb.z_score, rel=MIRROR), (la.z_score, lb.z_score)


# --------------------------------------------------------------------- #
#  Degenerate and extreme inputs (section 6)
# --------------------------------------------------------------------- #

def _two_looks(n, x):
    names = ["ctl", "v1"]
    points = [SequentialDataPoint(date=DAY0 + dt.timedelta(days=k), variant_name=label,
                                  visitors=m // (2 - k), conversions=y // (2 - k))
              for k in range(2) for label, m, y in zip(names, n, x)]
    return names, points


EXTREMES = [
    ([1000, 1000], [0, 0]),
    ([1000, 1000], [1000, 1000]),
    ([1000, 1000], [0, 1000]),
    ([1000, 1000], [1000, 0]),
    ([10**12, 10**12], [10**10, 10**10 + 10**6]),
    ([10**15, 10**15], [10**13, 10**13]),
    ([2, 10**12], [1, 10**11]),
]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n,x", EXTREMES)
def test_extreme_counts_give_sane_trajectories(method, n, x):
    names, points = _two_looks(n, x)
    options = OPTIONS[method].model_copy(update={"max_visitors": max(n) * 2})
    result = analyze(names, n, x, method=method, looks=points, options=options)
    for trajectory in result.comparisons:
        assert_sane(trajectory)
        for look in trajectory.looks:
            assert_sane(look)
