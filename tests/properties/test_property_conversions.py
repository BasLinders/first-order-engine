"""
Properties of the conversion methods of analyze(): fixed, exact and bayesian (roadmap C1.4,
docs/dev/design/property-tests.md sections 3 and 6).
"""

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from _strategies import (
    assert_fields,
    assert_sane,
    close,
    counts,
    labels,
    mirrored,
)
from foe import analyze
from foe.analysis import BayesianOptions, ExactOptions, FixedOptions
from foe.core.models import RiskFlag

FIXED = ["p_value", "uplift", "is_significant", "ci_diff", "ci_relative", "standard_error",
         "conversion_rate"]
EXACT = ["p_value", "uplift", "is_significant",
    "ci_diff", "ci_relative", "absolute_diff"]
BAYES = ["prob_beat_control", "prob_being_best", "expected_uplift", "expected_loss",
         "effective_sample_size", "prob_beat_control_mc_se", "prob_being_best_mc_se"]
SEEDED = BayesianOptions(seed=11, n_samples=10_000)
METHODS = [("fixed", None, FIXED), ("bayesian", SEEDED, BAYES)]


def _run(names, n, x, method="fixed", options=None):
    return analyze(names, n, x, method=method, options=options)


# --------------------------------------------------------------------- #
#  Invariance
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("method,options,fields", METHODS)
@given(data=counts())
def test_renaming_arms_changes_nothing(method, options, fields, data):
    n, x = data
    base = _run(labels(len(n)), n, x, method, options)
    # Another prefix keeps the challengers' sorted order, so input_hash is unchanged too.
    renamed = _run(["Control arm"] + \
                   [f"w{i}" for i in range(1, len(n))], n, x, method, options)
    assert renamed.analysis_settings.input_hash == base.analysis_settings.input_hash
    for a, b in zip(base.comparisons, renamed.comparisons):
        assert_fields(a, b, fields, rel=0.0, abs_tol=0.0)


@pytest.mark.parametrize("method,options,fields", METHODS)
@given(data=counts(min_arms=3), order=st.randoms(use_true_random=False))
def test_reordering_challengers_changes_no_comparison(method, options, fields, data, order):
    n, x = data
    if method == "bayesian":
        # Arms with the same counts swap their draws when reordered (section 5).
        assume(len(set(zip(n, x))) == len(n))
    names = labels(len(n))
    perm = [0] + order.sample(range(1, len(n)), len(n) - 1)
    base = _run(names, n, x, method, options)
    moved = _run([names[i] for i in perm], [n[i] for i in perm], [x[i] for i in perm],
                 method, options)
    by_label = {c.variant_label: c for c in moved.comparisons}
    for a in base.comparisons:
        # Bayesian: the same draws per arm (section 5); sums over arms may round differently.
        assert_fields(a, by_label[a.variant_label], fields, rel=1e-12)


@settings(max_examples=10)
@given(data=counts(min_arms=2, max_arms=2))
def test_bayesian_identical_arms_move_only_within_monte_carlo_error(data):
    """Two challengers with the same counts swap their draws when reordered (section 5): their
    results move, within Monte Carlo error."""
    (n0, n1), (x0, x1) = data
    a = _run(["ctl", "v1", "v2"], [n0, n1, n1], [
             x0, x1, x1], "bayesian", SEEDED).comparisons
    b = _run(["ctl", "v2", "v1"], [n0, n1, n1], [
             x0, x1, x1], "bayesian", SEEDED).comparisons
    by_label = {c.variant_label: c for c in b}
    for c in a:
        other = by_label[c.variant_label]
        se = max(c.prob_beat_control_mc_se, other.prob_beat_control_mc_se)
        assert abs(c.prob_beat_control - other.prob_beat_control) <= 5 * \
                   se * 2 ** 0.5 + 1e-12


# --------------------------------------------------------------------- #
#  Symmetry
# --------------------------------------------------------------------- #

# The score intervals are found by a root search: their limits mirror to its tolerance.
ROOT = 1e-7


def _assert_mirror(a, b):
    assert close(a.p_value, b.p_value), (a.p_value, b.p_value)
    assert close(a.ci_diff, mirrored(b.ci_diff), rel=ROOT,
                 abs_tol=1e-10), (a.ci_diff, b.ci_diff)
    assert a.is_significant == b.is_significant


@given(data=counts(min_arms=2, max_arms=2))
def test_fixed_swapping_control_and_challenger_mirrors(data):
    n, x = data
    a = _run(["c", "t"], n, x).comparisons[0]
    b = _run(["t", "c"], n[::-1], x[::-1]).comparisons[0]
    _assert_mirror(a, b)


@given(data=counts(min_arms=2, max_arms=2))
def test_fixed_counting_non_conversions_mirrors(data):
    n, x = data
    a = _run(["c", "t"], n, x).comparisons[0]
    b = _run(["c", "t"], n, [m - y for m, y in zip(n, x)]).comparisons[0]
    _assert_mirror(a, b)


@settings(max_examples=4)
@given(data=counts(min_arms=2, max_arms=2, max_visitors=20))
def test_exact_swap_and_complement_mirror(data):
    n, x = data
    a = _run(["c", "t"], n, x, "exact").comparisons[0]
    swapped = _run(["t", "c"], n[::-1], x[::-1], "exact").comparisons[0]
    complement = _run(["c", "t"], n, [m - y for m, y in zip(n, x)],
                      "exact").comparisons[0]
    for b in (swapped, complement):
        assert close(a.p_value, b.p_value, rel=1e-6), (a.p_value, b.p_value)
        assert a.is_significant == b.is_significant


@given(data=counts(min_arms=2, max_arms=2))
def test_bayesian_swapping_control_and_challenger_mirrors(data):
    """Each arm keeps its draws (section 5), so the swap mirrors to rounding. Arms with the
    same counts are the exception the note documents: they share a seed, and k tells them
    apart by their order. Counting non-conversions is no symmetry here: the lift prior is on
    the log ratio of the rates."""
    n, x = data
    assume((n[0], x[0]) != (n[1], x[1]))
    a = _run(["c", "t"], n, x, "bayesian", SEEDED).comparisons[0]
    b = _run(["t", "c"], n[::-1], x[::-1], "bayesian", SEEDED).comparisons[0]
    assert close(a.prob_beat_control, 1.0 - b.prob_beat_control, abs_tol=1e-12)


# --------------------------------------------------------------------- #
#  Monotonicity
# --------------------------------------------------------------------- #

@given(n=st.integers(20, 100_000), data=st.data())
def test_fixed_one_sided_p_falls_as_challenger_converts_more(n, data):
    x0 = data.draw(st.integers(0, n))
    x1 = data.draw(st.integers(0, n - 1))
    x2 = data.draw(st.integers(x1 + 1, n))
    opts = FixedOptions(alternative="greater")
    p1 = _run(["c", "t"], [n, n], [x0, x1], options=opts).comparisons[0].p_value
    p2 = _run(["c", "t"], [n, n], [x0, x2], options=opts).comparisons[0].p_value
    assert p2 <= p1 + 1e-12, (p1, p2)


@settings(max_examples=5)
@given(n=st.integers(5, 25), data=st.data())
def test_exact_one_sided_p_falls_as_challenger_converts_more(n, data):
    x0 = data.draw(st.integers(0, n))
    x1 = data.draw(st.integers(0, n - 1))
    opts = ExactOptions(alternative="greater")
    p1 = _run(["c", "t"], [n, n], [x0, x1], "exact", opts).comparisons[0].p_value
    p2 = _run(["c", "t"], [n, n], [x0, x1 + 1], "exact", opts).comparisons[0].p_value
    assert p2 <= p1 + 1e-9, (p1, p2)


# --------------------------------------------------------------------- #
#  Degenerate and extreme inputs (section 6)
# --------------------------------------------------------------------- #

B = 10 ** 12
EXTREMES = {
    "zero both": ([1000, 1000], [0, 0]),
    "full both": ([1000, 1000], [1000, 1000]),
    "zero vs full": ([1000, 1000], [0, 1000]),
    "zero control": ([1000, 1000], [0, 5]),
    "full control": ([1000, 1000], [1000, 995]),
    "n = 1": ([1, 1], [0, 1]),
    "n = 2": ([2, 2], [1, 2]),
    "n = 2 zero": ([2, 2], [0, 0]),
    "1e12": ([B, B], [3 * 10 ** 10, 3 * 10 ** 10 + 10 ** 6]),
    "1e12 zero": ([B, B], [0, 0]),
    "1e15": ([10 ** 15, 10 ** 15], [10 ** 13, 10 ** 13 + 10 ** 7]),
    "1e12 vs 2": ([B, 2], [3 * 10 ** 10, 1]),
    "one challenger at zero": ([5000, 5000, 5000], [100, 0, 120]),
}


@pytest.mark.parametrize("method,options", [("fixed", None), ("bayesian", SEEDED)])
@pytest.mark.parametrize("case", list(EXTREMES))
def test_extreme_counts_give_a_defined_result(method, options, case):
    n, x = EXTREMES[case]
    result = _run(labels(len(n)), n, x, method, options)
    for c in result.comparisons:
        assert_sane(c)
        if c.ci_diff if hasattr(c, "ci_diff") else None:
            assert -1.0 - 1e-12 <= c.ci_diff[0] and c.ci_diff[1] <= 1.0 + 1e-12
    if method == "fixed" and x[0] in (0, n[0]) and x[1] in (0, n[1]):
        assert RiskFlag.INSUFFICIENT_VARIANCE in result.risk_flags


# The exact test at 40 visitors an arm at most (decision 6).
EXACT_EXTREMES = {
    "zero both": ([40, 40], [0, 0]),
    "full both": ([40, 40], [40, 40]),
    "zero vs full": ([40, 40], [0, 40]),
    "n = 1": ([1, 1], [0, 1]),
    "n = 2": ([2, 2], [1, 2]),
    "n = 2 zero": ([2, 2], [0, 0]),
}


@pytest.mark.parametrize("case", list(EXACT_EXTREMES))
def test_exact_extreme_counts_give_a_defined_result(case):
    n, x = EXACT_EXTREMES[case]
    for c in _run(["c", "t"], n, x, "exact").comparisons:
        assert_sane(c)
